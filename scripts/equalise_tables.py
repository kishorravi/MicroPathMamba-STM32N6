"""Change of strict macro-F1 per equalisation step, with a paired bootstrap over tiles.

python scripts/equalise_tables.py --eq <results/equalise> --res <second-centre predictions> --out provenance/second_centre
Writes equalisation.csv and equalisation_recall.csv. Missing conditions are skipped.
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import CLASSES  # noqa: E402

STRICT = {"ADI": "ADI", "LYM": "LYM", "MUC": "MUC", "MUS": "MUS", "NOR": "NORM", "NORM": "NORM", "TUM": "TUM"}
BASE = {"stanford_resize": "stanford/resize", "stanford_scale": "stanford/scale", "tcga_resize": "tcga/resize"}


def load(f):
    z = np.load(f)
    lab, files = z["labels"].astype(str), z["files"].astype(str)
    keep = np.isin(lab, list(STRICT))
    y = np.array([CLASSES.index(STRICT[n]) for n in lab[keep]])
    o = np.argsort(files[keep])
    return files[keep][o], y[o], z["probs"][keep].argmax(1)[o]


def f1s(y, q, w):
    k = len(CLASSES)
    c = np.bincount(y * k + q, w, k * k).reshape(k, k)
    return 100 * np.mean((2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1))[np.unique(y)])


def compare(y, base, q, reps):
    rng, one, d = np.random.default_rng(0), np.ones(len(y)), []
    for _ in range(reps):
        w = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
        d.append(f1s(y, q, w) - f1s(y, base, w))
    return f1s(y, q, one), f1s(y, q, one) - f1s(y, base, one), *np.percentile(d, [2.5, 97.5])


def latex(t):
    """Two table bodies and macros for the manuscript: the forward test and the reverse test."""
    t = t.set_index(["set", "condition", "model"])
    models = ["micropathmamba", "micropathmamba_cnn", "efficientnet_lite0"]
    sign = lambda v: f"{v:+.1f}".replace("-", "$-$").replace("+", "$+$")  # noqa: E731

    def line(label, st, c):
        out = [label]
        for m in models:
            if (st, c, m) not in t.index:
                out += ["\\pend", "\\pend"]
                continue
            v = t.loc[(st, c, m)]
            out += [f"{v.macro_f1:.1f}", "--" if c == "none" else f"{sign(v.change)} ({sign(v.lo)} to {sign(v.hi)})"]
        return " & ".join(out) + " \\\\"

    def scaled(label, st, c):
        out = [label]
        for m in models:
            if (st, c, m) not in t.index:
                out += ["\\pend", "\\pend"]
                continue
            v = t.loc[(st, c, m)]
            out += [f"{v.macro_f1:.1f}", f"{sign(v.change_from_unmatched)} ({sign(v.lo_u)} to {sign(v.hi_u)})"]
        return " & ".join(out) + " \\\\"

    steps = [("none", "No equalization"), ("colour", "Colour, whole set"), ("macenko", "Colour, Macenko per tile"),
             ("sharpness", "Sharpness"), ("colour_sharpness", "Colour (set) and sharpness"),
             ("macenko_sharpness", "Colour (Macenko) and sharpness")]
    heads = [("stanford_resize", "Stanford, scale not matched"), ("stanford_scale", "Stanford, scale matched to training"),
             ("tcga_resize", "TCGA, scale not matched"),
             ("tcga_scale", "TCGA, scale matched, assuming 0.25\\,$\\mu$m per pixel")]
    fwd = []
    for st, h in heads:
        fwd.append(("\\midrule\n" if fwd else "") + f"\\multicolumn{{7}}{{l}}{{\\emph{{{h}}}}} \\\\")
        if st.endswith("_scale"):
            steps[0] = ("none", "Scale only")
            fwd += [scaled(lab, st, c) for c, lab in steps]
        else:
            fwd += [line(lab, st, c) for c, lab in steps]
        steps[0] = ("none", "No equalization")
    rev = [line("Unchanged", "crc7k", "none")]
    for st, h in [("stanford_resize", "Stanford"), ("tcga_resize", "TCGA")]:
        rev += [line(f"{h} {n}", "crc7k", f"{c}_{st}") for c, n in [("colour", "colour"), ("sharpness", "sharpness"),
                                                                     ("both", "colour and sharpness")]]
    return ("% written by scripts/equalise_tables.py\n\\newcommand{\\eqForward}{%\n" + "\n".join(fwd) + "\n}\n"
            "\\newcommand{\\eqReverse}{%\n" + "\n".join(rev) + "\n}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eq", type=Path, required=True)
    ap.add_argument("--res", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tex", type=Path)
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args()
    rows, rec = [], []
    for d in sorted(p for p in a.eq.iterdir() if p.is_dir()):
        for m in ["micropathmamba", "micropathmamba_cnn", "efficientnet_lite0"]:
            b = a.res / BASE[d.name] / f"{m}.npz" if d.name in BASE else d / "none" / f"{m}.npz"
            if not b.exists():
                continue
            fb, y, base = load(b)
            conds = [("none", b)] + [(c.name, c / f"{m}.npz") for c in sorted(d.iterdir()) if c.is_dir() and c.name != "none"]
            for c, f in conds:
                if not f.exists():
                    continue
                fq, yq, q = load(f)
                assert (fq == fb).all() and (yq == y).all(), f
                v = compare(y, base, q, a.reps)
                row = dict(zip(["set", "model", "condition", "macro_f1", "change", "lo", "hi"], (d.name, m, c, *v)))
                if d.name.endswith("_scale"):  # also against the same tiles before their scale was matched
                    f0, _, q0 = load(a.res / BASE[d.name.replace("_scale", "_resize")] / f"{m}.npz")
                    assert (f0 == fb).all()
                    row.update(zip(["change_from_unmatched", "lo_u", "hi_u"], compare(y, q0, q, a.reps)[1:]))
                rows.append(row)
                rec.append({"set": d.name, "model": m, "condition": c,
                            **{CLASSES[k]: 100 * (q[y == k] == k).mean() for k in np.unique(y)}})
    t = pd.DataFrame(rows)
    t.to_csv(a.out / "equalisation.csv", index=False, float_format="%.2f")
    pd.DataFrame(rec).to_csv(a.out / "equalisation_recall.csv", index=False, float_format="%.1f")
    for f in a.eq.glob("settings_*.json"):
        shutil.copy(f, a.out / f"equalisation_{f.name}")
    if a.tex:
        a.tex.write_text(latex(t))
    print(t.round(2).to_string())


if __name__ == "__main__":
    main()
