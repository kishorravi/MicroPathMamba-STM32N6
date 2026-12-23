"""Describe the second-centre shift: per-class errors at both scales, and tile colour and sharpness.

python scripts/domain_shift_tables.py --res <predictions> --dl <tiles> --out provenance/second_centre
Descriptive only: written after the scores were known and used for no test or model choice.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import CLASSES  # noqa: E402

STRICT = {"ADI": "ADI", "LYM": "LYM", "MUC": "MUC", "MUS": "MUS", "NOR": "NORM", "TUM": "TUM"}
SETS = {"crc7k": "crc7k/CRC-VAL-HE-7K", "stanford": "starc/STANFORD-CRC-HE-VAL-SMALL",
        "tcga": "tcga/STANFORD-TCGA-CRC-HE-20K-NORMALIZED"}


def errors(res, model):
    rows = []
    for view in ["stanford/resize", "stanford/scale", "tcga/resize"]:
        z = np.load(res / view / f"{model}.npz")
        names, pred = z["labels"].astype(str), z["probs"].argmax(1)
        for n, c in STRICT.items():
            share = np.bincount(pred[names == n], minlength=9) / (names == n).sum()
            rows.append({"view": view, "class": n, "n": (names == n).sum(), "recall": share[CLASSES.index(c)],
                         **{f"to_{k}": v for k, v in zip(CLASSES, share)}})
    return pd.DataFrame(rows)


def sharpness(im):
    """SD of the Laplacian of the grey image."""
    g = np.asarray(im, float).mean(2)
    return (4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]).std()


def tiles(dl, per_class, seed=0):
    rng, rows = np.random.default_rng(seed), []
    for name, d in SETS.items():
        for n, c in STRICT.items():
            files = sorted((dl / d / (c if name == "crc7k" else n)).iterdir())
            for i in rng.choice(len(files), min(per_class, len(files)), replace=False):
                im = Image.open(files[i]).convert("RGB")
                native = np.asarray(im, float)
                tissue = native[native.mean(2) < 220]  # leave out glass and fat vacuoles
                rgb = tissue.mean(0) if len(tissue) else np.full(3, np.nan)
                rows.append({"set": name, "class": n, "R": rgb[0], "G": rgb[1], "B": rgb[2],
                             "sharpness_input": sharpness(im.resize((224, 224), Image.BILINEAR)),
                             "sharpness_05um": sharpness(im if name == "crc7k" else im.resize((128, 128), Image.BILINEAR))})
    return pd.DataFrame(rows).groupby(["set", "class"]).mean().reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, required=True)
    ap.add_argument("--dl", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="micropathmamba")
    ap.add_argument("--per-class", type=int, default=300)
    a = ap.parse_args()
    e, t = errors(a.res, a.model), tiles(a.dl, a.per_class)
    e.to_csv(a.out / "student_errors_by_view.csv", index=False, float_format="%.4f")
    t.to_csv(a.out / "tile_colour_sharpness.csv", index=False, float_format="%.2f")
    print((e.set_index(["view", "class"]) * 1).round(3).to_string())
    print(t.round(1).to_string())
    print(t.groupby("set").mean(numeric_only=True).round(1).to_string())


if __name__ == "__main__":
    main()
