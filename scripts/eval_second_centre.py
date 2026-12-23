"""Score saved second-centre predictions with the label mapping fixed in docs/second_centre_plan.md.

python scripts/eval_second_centre.py --preds results/starc/*.npz --out results/starc_summary.csv
Each npz holds probs (N, 9) in the order of common.CLASSES, and labels (N,) as STARC-9 class names.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import CLASSES, ece_score  # noqa: E402

STRICT = {"ADI": "ADI", "LYM": "LYM", "MUC": "MUC", "MUS": "MUS", "NOR": "NORM", "TUM": "TUM"}
EXTENDED = {**STRICT, "NCS": "DEB", "FCT": "STR"}


def score(probs, names, mapping):
    """Macro-F1 and balanced accuracy over the mapped classes; arg-max over all nine outputs."""
    keep = np.isin(names, list(mapping))
    y = np.array([CLASSES.index(mapping[n]) for n in names[keep]])
    p, pred = probs[keep], probs[keep].argmax(1)
    cls = sorted(set(y))
    f1 = f1_score(y, pred, labels=cls, average=None, zero_division=0)
    out = {"n": int(keep.sum()), "accuracy": (pred == y).mean(), "macro_f1": f1.mean(),
           "balanced_accuracy": np.mean([(pred[y == c] == c).mean() for c in cls]), "ece": ece_score(p, y)}
    return {**out, **{f"f1_{CLASSES[c]}": v for c, v in zip(cls, f1)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for f in a.preds:
        z = np.load(f)
        for kind, m in [("strict", STRICT), ("extended", EXTENDED)]:
            rows.append({"model": Path(f).stem, "classes": kind, **score(z["probs"], z["labels"].astype(str), m)})
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
