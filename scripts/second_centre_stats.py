"""Tests H1 and H2 of docs/second_centre_plan.md, and tile-bootstrap intervals, from saved predictions.

python scripts/second_centre_stats.py h1 --preds results/stanford/resize
python scripts/second_centre_stats.py h2 --preds results/occlusion
python scripts/second_centre_stats.py ci --preds results/stanford/resize --ref micropathmamba --out ci.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_second_centre import CLASSES, STRICT, score  # noqa: E402

A, B = "micropathmamba", "micropathmamba_cnn"
RUNS = [f"f{f}_s{s}" for f in range(3) for s in (1, 2, 3)]


def load(f):
    z = np.load(f)
    return z["probs"], z["labels"]


def paired(diff, name):
    """Two-sided paired t-test on differences in points, with 95% CI and the +/-1.0 point equivalence check."""
    d = np.asarray(diff)
    n, m, sd = len(d), d.mean(), d.std(ddof=1)
    half = {q: stats.t.ppf(0.5 + q / 2, n - 1) * sd / np.sqrt(n) for q in (0.90, 0.95)}
    return {"test": name, "pairs": n, "mean_diff": m, "sd": sd, "ci95_lo": m - half[0.95], "ci95_hi": m + half[0.95],
            "p": stats.ttest_1samp(d, 0).pvalue, "equivalent_1pt": abs(m) + half[0.90] < 1.0}


def pairs(folder):
    found = [r for r in RUNS if all((folder / f"{m}_{r}.npz").exists() for m in (A, B))]
    if len(found) < 5:
        sys.exit(f"{len(found)} complete pairs in {folder}: the plan allows no test below 5")
    if len(found) < 9:
        print(f"EXPLORATORY: only {len(found)} of 9 pairs")
    return found


def h1(root):
    d = []
    for r in pairs(root):
        s = []
        for m in (A, B):
            p, y = load(root / f"{m}_{r}.npz")
            s.append(100 * score(p, y.astype(str), STRICT)["macro_f1"])
        print(r, *np.round(s, 2))
        d.append(s[0] - s[1])
    return pd.DataFrame([paired(d, "H1 strict macro-F1")])


def h2(root):
    def f1(f):
        p, y = load(f)
        return 100 * f1_score(y, p.argmax(1), average="macro")

    runs, rows = pairs(root / "occ50"), []
    for level in ("occ25", "occ50"):
        drop = {m: np.array([f1(root / "occ00" / f"{m}_{r}.npz") - f1(root / level / f"{m}_{r}.npz") for r in runs])
                for m in (A, B)}
        # positive: the student loses less than its CNN ablation
        rows.append({**paired(drop[B] - drop[A], f"H2 {level}"), "drop_student": drop[A].mean(), "drop_cnn": drop[B].mean()})
    return pd.DataFrame(rows)


def ci(root, ref, reps):
    """Percentile intervals over tiles for strict macro-F1 and for the paired difference from --ref."""
    files = sorted(root.glob("*.npz"))
    y = load(files[0])[1].astype(str)
    keep = np.isin(y, list(STRICT))
    t = np.array([CLASSES.index(STRICT[n]) for n in y[keep]])
    cls, k = np.unique(t), len(CLASSES)
    pred = {}
    for f in files:
        p, yy = load(f)
        assert (yy.astype(str) == y).all(), f"{f}: tiles differ"
        pred[f.stem] = p[keep].argmax(1)

    def f1s(q, w):
        c = np.bincount(t * k + q, w, k * k).reshape(k, k)
        tp = np.diag(c)
        return 100 * np.mean((2 * tp / np.maximum(c.sum(0) + c.sum(1), 1))[cls])

    rng, boot = np.random.default_rng(0), {m: [] for m in pred}
    for _ in range(reps):
        w = np.bincount(rng.integers(len(t), size=len(t)), minlength=len(t))
        for m, q in pred.items():
            boot[m].append(f1s(q, w))
    rows, one = [], np.ones(len(t))
    for m, q in pred.items():
        d = np.array(boot[m]) - np.array(boot[ref])
        rows.append({"model": m, "macro_f1": f1s(q, one), "lo": np.percentile(boot[m], 2.5), "hi": np.percentile(boot[m], 97.5),
                     f"minus_{ref}": f1s(q, one) - f1s(pred[ref], one), "d_lo": np.percentile(d, 2.5), "d_hi": np.percentile(d, 97.5)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["h1", "h2", "ci"])
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--ref", default=A)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--out")
    a = ap.parse_args()
    df = {"h1": lambda: h1(a.preds), "h2": lambda: h2(a.preds), "ci": lambda: ci(a.preds, a.ref, a.reps)}[a.what]()
    print(df.round(4).to_string())
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
