"""Strict six-class results of every model at the original and the training scale, as one JSON file.

python scripts/second_centre_all.py --stanford <predictions/stanford> --tcga <predictions/tcga> --out all_models.json [--only swin_t ...]
Reads <set>/resize/<model>.npz (primary) and <set>/scale/<model>.npz (sensitivity). For each: macro-F1 with a bootstrap interval over tiles,
the confusion matrix (six true classes by nine outputs), precision and recall; and the paired change from matching the scale.
Precision counts the strict tiles only, so tiles of the classes left out of the endpoint do not enter it.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import CLASSES  # noqa: E402

STRICT = {"ADI": "ADI", "LYM": "LYM", "MUC": "MUC", "MUS": "MUS", "NOR": "NORM", "TUM": "TUM"}
ROWS = [CLASSES.index(c) for c in STRICT.values()]


def load(f):
    z = np.load(f)
    lab = z["labels"].astype(str)
    keep = np.isin(lab, list(STRICT))
    y = np.array([CLASSES.index(STRICT[n]) for n in lab[keep]])
    o = np.argsort(z["files"].astype(str)[keep])
    return y[o], z["probs"][keep].argmax(1)[o]


def matrix(y, q, w=None):
    return np.bincount(y * 9 + q, w, 81).reshape(9, 9)


def f1(c):
    return 100 * np.mean((2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1))[ROWS])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stanford", type=Path, required=True)
    ap.add_argument("--tcga", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args()
    out = {}
    for name, root in [("stanford", a.stanford), ("tcga", a.tcga)]:
        for f in sorted({p.name for v in ("resize", "scale") for p in (root / v).glob("*.npz")}):
            m = f[:-4]
            if a.only and m not in a.only:
                continue
            d = {v: load(root / v / f) for v in ("resize", "scale") if (root / v / f).exists()}
            y = next(iter(d.values()))[0]
            assert all((q[0] == y).all() for q in d.values()), (name, m)
            rng, boot = np.random.default_rng(0), {v: [] for v in d}
            for _ in range(a.reps):
                w = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
                for v in d:
                    boot[v].append(f1(matrix(y, d[v][1], w)))
            r = {}
            for v in d:
                c = matrix(y, d[v][1])
                r[v] = {"n": len(y), "macro_f1": round(f1(c), 3), "ci": np.percentile(boot[v], [2.5, 97.5]).round(3).tolist(),
                        "accuracy": round(100 * np.trace(c) / len(y), 3), "confusion": c[ROWS].astype(int).tolist(),
                        "precision": [round(100 * c[k, k] / max(c[:, k].sum(), 1), 2) for k in ROWS],
                        "recall": [round(100 * c[k, k] / c[k].sum(), 2) for k in ROWS]}
            if len(d) == 2:
                x = np.array(boot["scale"]) - np.array(boot["resize"])
                r["change"] = [round(r["scale"]["macro_f1"] - r["resize"]["macro_f1"], 3), *np.percentile(x, [2.5, 97.5]).round(3).tolist()]
            out.setdefault(name, {})[m] = r
            print(name, m, {v: r[v]["macro_f1"] for v in d}, r.get("change"), flush=True)
    a.out.write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
