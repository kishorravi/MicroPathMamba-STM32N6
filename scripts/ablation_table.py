"""SSD-mixer ablation table: accuracy (mean +- SD over runs), size, MACs and INT8 accuracy per variant.

python scripts/ablation_table.py --runs runs_v2 --int8 results_v2/int8 --out results_v2/ablation_ssd.csv \
    --tex paper/tables/ablation_ssd.tex

Accuracy columns are over every f<fold>_s<seed> run found; dAcc is the paired difference to the
deployed student on the cells both have (same batches and initial weights, see train_pack.py).
Board latency is not here: add it from the ST Edge AI validate runs (stm32/README.md).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import build_model  # noqa: E402

ROWS = [  # (model, axis, setting)
    ("micropathmamba", "deployed", "2 blocks, N=16, 4 heads, bidir. SSD"),
    ("micropathmamba_cnn", "blocks", "0 (no SSM)"),
    ("micropathmamba_b1", "blocks", "1"),
    ("micropathmamba_n4", "state size", "N=4"),
    ("micropathmamba_n8", "state size", "N=8"),
    ("micropathmamba_n32", "state size", "N=32"),
    ("micropathmamba_h2", "heads", "2"),
    ("micropathmamba_h8", "heads", "8"),
    ("micropathmamba_causal", "direction", "causal (forward only)"),
    ("micropathmamba_nodecay", "mixer", "SSD without decay"),
    ("micropathmamba_attn", "mixer", "softmax attention"),
]


def runs_of(root, m):
    out = {}
    for f in sorted(Path(root, m).glob("f*_s*/metrics.json")):
        d = json.loads(f.read_text())
        if "external_7k" in d:
            out[f.parent.name] = d
    return out


def int8_of(root, m, variant):
    accs = [json.loads(f.read_text())["accuracy"] for f in Path(root).glob(f"{m}_f*_s*_{variant}/metrics.json")]
    return (100 * np.mean(accs), len(accs)) if accs else (np.nan, 0)


ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs_v2")
ap.add_argument("--int8", default="results_v2/int8")
ap.add_argument("--out", default="results_v2/ablation_ssd.csv")
ap.add_argument("--tex", default=None)
a = ap.parse_args()

from torch.utils.flop_counter import FlopCounterMode  # noqa: E402
ref = runs_of(a.runs, "micropathmamba")
rows = []
for m, axis, setting in ROWS:
    net = build_model(m, 9, pretrained=False).eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        net(torch.randn(1, 3, 224, 224))
    r = dict(model=m, axis=axis, setting=setting, params_M=sum(p.numel() for p in net.parameters()) / 1e6,
             mmacs=fc.get_total_flops() / 2e6)
    rs = runs_of(a.runs, m)
    ext = np.array([100 * d["external_7k"]["accuracy"] for d in rs.values()])
    r.update(n_runs=len(rs), ext_acc=ext.mean() if len(ext) else np.nan, ext_sd=ext.std(ddof=1) if len(ext) > 1 else np.nan,
             ext_mcc=np.mean([d["external_7k"]["mcc"] for d in rs.values()]) if rs else np.nan,
             ext_f1=100 * np.mean([d["external_7k"]["f1_macro"] for d in rs.values()]) if rs else np.nan,
             int_acc=100 * np.mean([d["internal_cv"]["accuracy"] for d in rs.values()]) if rs else np.nan)
    common = sorted(set(rs) & set(ref))
    diff = [100 * (rs[c]["external_7k"]["accuracy"] - ref[c]["external_7k"]["accuracy"]) for c in common]
    r.update(d_ext_acc=np.mean(diff) if diff and m != "micropathmamba" else np.nan, n_paired=len(common))
    r["int8_decayfp"], _ = int8_of(a.int8, m, "decayfp")
    r["int8_npudecay"], _ = int8_of(a.int8, m, "npudecay")
    rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

df = pd.DataFrame(rows)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(a.out, index=False)
if a.tex:
    f = lambda v, d=2: "--" if pd.isna(v) else f"{v:.{d}f}"  # noqa: E731
    lines = [r"\begin{tabular}{llrrcrrrr}", r"\toprule",
             r"Axis & Setting & Params (M) & MMACs & $n$ & Ext.\ acc.\ (\%) & $\Delta$ (pp) & INT8 dec.\ FP & INT8 all \\",
             r"\midrule"]
    for _, r in df.iterrows():
        acc = f(r.ext_acc) + ("" if pd.isna(r.ext_sd) else rf" $\pm$ {f(r.ext_sd)}")
        lines.append(f"{r.axis} & {r.setting} & {f(r.params_M, 3)} & {f(r.mmacs, 1)} & {r.n_runs} & {acc} & "
                     f"{f(r.d_ext_acc)} & {f(r.int8_decayfp)} & {f(r.int8_npudecay)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(a.tex).write_text("\n".join(lines) + "\n")
    print("wrote", a.tex)
