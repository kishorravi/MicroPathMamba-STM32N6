"""
How local does INT8 make the bidirectional SSD mixer of a trained student? (Property P3 in
tests/test_ssd_properties.py, measured on real patches.)

INT8 rounds exp(-|c_i - c_j|) to exactly 0 when |c_i - c_j| > ln(2/s) (s = quantisation step,
ln(510) = 6.24 for a [0, 1] uint8-equivalent range). Because c is monotone, what survives is a
contiguous window around each token. This script reports, per block and head, the mean window width
in tokens (out of 49) and the fraction of the mask that INT8 sets to zero.

python scripts/ssd_int8_window.py --ckpt runs/micropathmamba/f0_s1/best.pt --data CRC-VAL-HE-7K --n 512
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import PatchDataset, eval_tf, list_folder  # noqa: E402
from models import build_model  # noqa: E402
from models.micropathmamba import SSDMixer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="micropathmamba")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--thr", type=float, default=float(np.log(510)))
a = ap.parse_args()

m = build_model(a.model, 9, pretrained=False)
m.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
m.eval()
stats = {}


def hook(name):
    def f(mod, inp, _):
        x = inp[0]
        u = mod.in_proj(x)
        xs = torch.nn.functional.silu(mod.dw_ssm(u[:, : mod.half]))
        p = mod.bcdt(xs).flatten(2)
        dt = mod.dt_max * torch.sigmoid(p[:, 2 * mod.d_state:])
        c = torch.cumsum(dt * torch.exp(mod.A_log).view(1, -1, 1), -1)           # |A| * cumsum(dt)
        D = (c.unsqueeze(-1) - c.unsqueeze(-2)).abs()
        keep = (D <= a.thr).float()
        stats.setdefault(name, []).append(torch.stack([keep.sum(-1).mean(-1), 1 - keep.mean((-1, -2))], -1))
    return f


for name, mod in m.named_modules():
    if isinstance(mod, SSDMixer):
        mod.register_forward_hook(hook(name))
df = list_folder(a.data).sample(n=a.n, random_state=0)
with torch.no_grad():
    for x, _ in DataLoader(PatchDataset(df, eval_tf(224)), 64):
        m(x)
for name, s in stats.items():
    s = torch.cat(s).mean(0)                                                       # (H, 2)
    A = torch.exp(dict(m.named_modules())[name].A_log).tolist()
    for h, (w, z) in enumerate(s.tolist()):
        print(f"{name} head {h}: |A|={A[h]:.2f}  INT8 window {w:.1f}/49 tokens, {100 * z:.0f}% of mask zeroed")
