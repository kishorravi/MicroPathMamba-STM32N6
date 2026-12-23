"""H2 of docs/second_centre_plan.md: CRC-VAL-HE-7K with 25% or 50% of the 32 px cells replaced by the training mean.

The occluded cells depend only on the image index and the level, so every model sees the same images.
python scripts/occlusion_7k.py --data CRC-VAL-HE-7K --out results/occlusion --model name@registry_name=checkpoint
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import PatchDataset, eval_tf, get_device, list_folder, predict  # noqa: E402

LEVELS = {"occ00": 0, "occ25": 12, "occ50": 25}          # cells out of 49


class Occluded(Dataset):
    def __init__(self, base, cells):
        self.base, self.cells = base, cells

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        for c in np.random.default_rng([self.cells, i]).permutation(49)[:self.cells]:
            r, k = divmod(int(c), 7)
            x[:, 32 * r:32 * r + 32, 32 * k:32 * k + 32] = 0      # 0 after normalisation is the mean colour
        return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from models import build_model
    dev, df = get_device(), list_folder(a.data)
    for spec in a.model:
        name, path = spec.split("=", 1)
        m = build_model(name.split("@")[-1], 9, pretrained=False)
        m.load_state_dict(torch.load(path, map_location="cpu"))
        m.to(dev)
        for level, cells in LEVELS.items():
            f = Path(a.out) / level / f"{name.split('@')[0]}.npz"
            if f.exists():
                continue
            p, y = predict(m, DataLoader(Occluded(PatchDataset(df, eval_tf()), cells), 128, num_workers=a.workers), dev)
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f, probs=p, labels=y)
            print(f, round(float((p.argmax(1) == y).mean()), 4), flush=True)


if __name__ == "__main__":
    main()
