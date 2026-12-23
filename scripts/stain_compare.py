"""Paired bootstrap of robustness drops between two models on the same perturbed images.

python scripts/stain_compare.py --dir results/stain --pair micropathmamba:micropathmamba_cnn ...
Reports, per condition, the macro-F1 drop (condition - clean) of each model and the difference
of drops (A - B) with a 95% bootstrap CI over images (2000 resamples, paired).
"""
import argparse, csv
from pathlib import Path
import numpy as np

CONDS = ["hed_0.01", "hed_0.02", "hed_0.04", "hsv", "jpeg_q50", "jpeg_q30", "blur_s1.0", "zoom_1.75"]


def macro_f1_many(y, p, idx):
    """macro-F1 for each bootstrap index row (B x n)."""
    yy, pp = y[idx], p[idx]; f = 0
    for k in range(9):
        tp = ((yy == k) & (pp == k)).sum(1); fp = ((yy != k) & (pp == k)).sum(1); fn = ((yy == k) & (pp != k)).sum(1)
        f = f + 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return f / 9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--pair", nargs="+", required=True)
    ap.add_argument("--B", type=int, default=2000); ap.add_argument("--out")
    a = ap.parse_args(); d = Path(a.dir)
    y = np.load(d / "labels.npy"); n = len(y)
    rng = np.random.default_rng(0)
    idx = np.vstack([np.arange(n)] + [rng.integers(0, n, n) for _ in range(a.B)])
    pred = lambda m, c: np.load(d / m / f"{c}.npz")["probs"].argmax(1)
    rows = []
    for pr in a.pair:
        A, B = pr.split(":")
        fA0, fB0 = macro_f1_many(y, pred(A, "clean"), idx), macro_f1_many(y, pred(B, "clean"), idx)
        for c in CONDS:
            dA = macro_f1_many(y, pred(A, c), idx) - fA0; dB = macro_f1_many(y, pred(B, c), idx) - fB0
            diff = (dA - dB) * 100
            lo, hi = np.percentile(diff[1:], [2.5, 97.5])
            rows.append(dict(A=A, B=B, condition=c, dropA=round(dA[0] * 100, 2), dropB=round(dB[0] * 100, 2),
                             diff=round(diff[0], 2), ci_lo=round(lo, 2), ci_hi=round(hi, 2),
                             sig="yes" if lo > 0 or hi < 0 else "no"))
    for r in rows: print(r)
    if a.out:
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
