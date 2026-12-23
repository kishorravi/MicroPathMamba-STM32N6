"""Tables and in-text numbers of the revision draft (paper/revision), from the saved second-centre predictions.

python scripts/revision_tables.py --res <folder with stanford/ and tcga/> [--occ <occlusion folder>]
Writes provenance/second_centre/*.csv and paper/revision/generated.tex. Anything without data is printed as "pending".
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_second_centre import CLASSES, EXTENDED, STRICT, score  # noqa: E402
from second_centre_stats import A, B, RUNS, ci, paired  # noqa: E402

SAME = {c: c for c in STRICT.values()}          # the same six classes on CRC-VAL-HE-7K
# name in the prediction files, name in the paper, INT8 graph on the second-centre tiles
MODELS = [("efficientnet_lite0", "EfficientNet-Lite0", "efficientnet_lite0_int8"),
          ("mobilenetv4_s", "MobileNetV4-Conv-S", "mobilenetv4_s_int8_best"),
          ("repvit_m0_9", "RepViT-M0.9", "repvit_m0_9_int8_best"),
          ("fastvit_t8", "FastViT-T8", "fastvit_t8_int8_best"),
          ("mobilenetv3_s", "MobileNetV3-Small", "mobilenetv3_s_int8_best"),
          ("mobileone_s0", "MobileOne-S0", "mobileone_s0_int8_best"),
          (B, "MicroPathMamba-CNN (no SSM)", "micropathmamba_cnn_int8"),
          (A, r"\textbf{MicroPathMamba} (no KD)", "student_nokd_int8"),
          ("micropathmamba_kd-mambavision_t", "MicroPathMamba (KD)", "student_int8"),
          ("micropathmamba_tiny", "MicroPathMamba-tiny", None)]
PEND = r"\pend"


def seven(m):
    f = ROOT / f"predictions/fold0_seed1/{m}/f0_s1/ext_preds.npz"
    z = np.load(f)
    return 100 * score(z["probs"], np.array(CLASSES)[z["labels"]], SAME)["macro_f1"]


def metrics(f, mapping=STRICT):
    if not f.exists():
        return None
    z = np.load(f)
    return {k: 100 * v if k != "n" else v for k, v in score(z["probs"], z["labels"].astype(str), mapping).items()}


def num(v, f="{:.1f}"):
    return PEND if v is None else f.format(v)


def sgn(v, d=1):
    return PEND if v is None else f"${v:+.{d}f}$"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, required=True)
    ap.add_argument("--occ", type=Path)
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args()
    prov, macro, body, rows = ROOT / "provenance/second_centre", {}, [], []
    prov.mkdir(parents=True, exist_ok=True)
    boots = {}
    for k in ("stanford", "tcga"):
        d = a.res / k / "resize"
        if (d / f"{A}.npz").exists():
            boots[k] = ci(d, A, a.reps).set_index("model")
            boots[k].round(3).to_csv(prov / f"{k}_strict_bootstrap.csv")
            full = [{"model": f.stem, "classes": n, **metrics(f, m)} for f in sorted(d.glob("*.npz"))
                    for n, m in (("strict", STRICT), ("extended", EXTENDED))]
            pd.DataFrame(full).round(3).to_csv(prov / f"{k}_metrics.csv", index=False)
    for m, name, q in MODELS:
        r = {"model": m, "crc7k_six": seven(m)}
        for k in ("stanford", "tcga"):
            for tag, x in (("", m), ("_int8", q)):
                e = metrics(a.res / k / "resize" / f"{x}.npz") if x else None
                r[k + tag] = e and e["macro_f1"]
            e = metrics(a.res / k / "resize" / f"{m}.npz", EXTENDED)
            r[k + "_ext"] = e and e["macro_f1"]
        e = metrics(a.res / "stanford/scale" / f"{m}.npz")
        r["stanford_scale"] = e and e["macro_f1"]
        rows.append(r)
        b = boots.get("stanford")
        iv = f" ({b.lo[m]:.1f}--{b.hi[m]:.1f})" if b is not None and m in b.index else ""
        int8 = "--" if q is None else num(r["stanford_int8"])
        tint8 = "--" if q is None or m not in (A, B, "micropathmamba_kd-mambavision_t") else num(r["tcga_int8"])
        body.append(f"{name} & {r['crc7k_six']:.1f} & {num(r['stanford'])}{iv} & "
                    f"{sgn(None if r['stanford'] is None else r['stanford'] - r['crc7k_six'])} & {int8} & "
                    f"{num(r['stanford_ext'])} & {num(r['stanford_scale'])} & {num(r['tcga'])} & {tint8} \\\\")
    t = pd.DataFrame(rows).set_index("model")
    t.round(3).to_csv(prov / "table_second_centre.csv")
    macro["scTable"] = "%\n" + "\n".join(body) + "\n"

    def v(m, c):
        x = t.loc[m, c]
        return None if x is None or pd.isna(x) else float(x)

    diff = lambda m, c, d: None if v(m, c) is None or v(m, d) is None else v(m, c) - v(m, d)  # noqa: E731
    for tag, m in (("Stu", A), ("Cnn", B), ("Eff", "efficientnet_lite0"), ("Mfour", "mobilenetv4_s"), ("Rep", "repvit_m0_9")):
        macro[f"sevenSix{tag}"] = num(v(m, "crc7k_six"))
        macro[f"stan{tag}"], macro[f"tcga{tag}"] = num(v(m, "stanford")), num(v(m, "tcga"))
        macro[f"scale{tag}"] = num(v(m, "stanford_scale"))
        dq = diff(m, "stanford_int8", "stanford")
        macro[f"stanQ{tag}"] = sgn(dq)
    for c in ("stanford", "tcga"):
        drop = [v(m, "crc7k_six") - v(m, c) for m, _, _ in MODELS if v(m, c) is not None]
        macro[f"{c[:4]}DropMin"], macro[f"{c[:4]}DropMax"] = (num(min(drop)), num(max(drop))) if drop else (PEND, PEND)
    b = boots.get("stanford")
    for tag, m in (("Cnn", B), ("Eff", "efficientnet_lite0"), ("Mfour", "mobilenetv4_s")):
        x = b.loc[m] if b is not None and m in b.index else None
        macro[f"dStan{tag}"] = PEND if x is None else (f"{x[f'minus_{A}']:+.1f} points (95\\% CI {x.d_lo:+.1f} to {x.d_hi:+.1f})"
                                                       .replace("+", "$+$").replace("-", "$-$"))

    # H1 and H2: per-run macro-F1 printed by colab/report.py (packed_runs.csv: set, run, model, macro_f1), and local files
    runs = pd.read_csv(prov / "packed_runs.csv") if (prov / "packed_runs.csv").exists() else pd.DataFrame(
        columns=["set", "run", "model", "macro_f1"])
    got = {(r.set, r.run, r.model): r.macro_f1 for r in runs.itertuples()}
    for k, d in (("stanford", "stanford/resize"), ("stanford_scale", "stanford/scale"), ("tcga", "tcga/resize"), ("tcga_scale", "tcga/scale")):
        for r in RUNS:
            for m in (A, B, "efficientnet_lite0", "mobilenetv4_s", "repvit_m0_9"):
                e = metrics(a.res / d / f"{m}_{r}.npz")
                if e:
                    got[k, r, m] = e["macro_f1"]
    for lv in ("occ00", "occ25", "occ50"):
        for r in RUNS:
            for m in (A, B):
                f = a.occ and a.occ / lv / f"{m}_{r}.npz"
                if f and f.exists():
                    z = np.load(f)
                    got[lv, r, m] = 100 * f1_score(z["labels"], z["probs"].argmax(1), average="macro")
    pd.DataFrame([(*k, round(x, 3)) for k, x in sorted(got.items())], columns=["set", "run", "model", "macro_f1"]).to_csv(
        prov / "packed_runs.csv", index=False)

    def both(k):
        return [r for r in RUNS if (k, r, A) in got and (k, r, B) in got]

    h = []
    for k in ("stanford", "stanford_scale", "tcga", "tcga_scale"):
        if len(both(k)) >= 5:
            s, c = (np.array([got[k, r, m] for r in both(k)]) for m in (A, B))
            h.append({**paired(s - c, k), "student": s.mean(), "student_sd": s.std(ddof=1), "cnn": c.mean(),
                      "cnn_sd": c.std(ddof=1), "wins": int((s > c).sum())})
    full = [r for r in both("occ00") if r in both("occ25") and r in both("occ50")]
    for lv in ("occ25", "occ50"):
        if len(full) >= 5:
            s, c = (np.array([got["occ00", r, m] - got[lv, r, m] for r in full]) for m in (A, B))
            h.append({**paired(c - s, f"H2 {lv}"), "student": s.mean(), "student_sd": s.std(ddof=1), "cnn": c.mean(),
                      "cnn_sd": c.std(ddof=1), "wins": int((s < c).sum())})
    if h:
        pd.DataFrame(h).round(4).to_csv(prov / "tests.csv", index=False)
    for k, tag in (("stanford", "hOneStan"), ("stanford_scale", "hOneScale"), ("tcga", "hOneTcga"),
                   ("tcga_scale", "hOneTcgaScale"), ("H2 occ25", "hTwoA"), ("H2 occ50", "hTwoB")):
        x = next((y for y in h if y["test"] == k), None)
        macro[tag] = PEND if x is None else (f"{x['mean_diff']:+.2f} points (95\\% CI {x['ci95_lo']:+.2f} to {x['ci95_hi']:+.2f}, "
                                             f"$p={x['p']:.{2 if x['p'] >= 0.095 else 3}f}$, {x['pairs']} pairs)").replace("+", "$+$").replace(" -", " $-$").replace("(-", "($-$")
        macro[tag] = "$-$" + macro[tag][1:] if macro[tag][0] == "-" else macro[tag]
    # mean and sample SD of the paired multi-seed runs, each model on the runs it has
    five = [("efficientnet_lite0", "EfficientNet-Lite0"), ("mobilenetv4_s", "MobileNetV4-Conv-S"), ("repvit_m0_9", "RepViT-M0.9"),
            (B, "MicroPathMamba-CNN (no SSM)"), (A, r"\textbf{MicroPathMamba}")]
    sets, lines, multi = ("stanford", "stanford_scale", "tcga", "tcga_scale"), [], []
    for m, name in five:
        cells = []
        for k in sets:
            rs = both(k)
            x = np.array([got[k, r, m] for r in rs if (k, r, m) in got])
            y = np.array([got[k, r, A] for r in rs if (k, r, m) in got])
            ok = len(x) >= 5
            multi.append({"set": k, "model": m, "runs": len(x), "mean": x.mean() if ok else None, "sd": x.std(ddof=1) if ok else None,
                          "minus_student": (x - y).mean() if ok else None, "p": stats.ttest_rel(x, y).pvalue if ok and m != A else None})
            cells.append(f"{x.mean():.1f} $\\pm$ {x.std(ddof=1):.1f} & " + ("--" if m == A else f"${(x - y).mean():+.1f}$") if ok
                         else "-- & --")
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    pd.DataFrame(multi).round(4).to_csv(prov / "multi_seed_summary.csv", index=False)
    n5 = {k: next(x["runs"] for x in multi if x["set"] == k and x["model"] == A) for k in sets}
    c = [n5[k] for k in sets]
    macro["msRunsNote"] = (f"{c[0]} runs per model" if len(set(c)) == 1 else f"{c[0]}, {c[1]}, {c[2]} and {c[3]} runs per model in the four columns"
                           ) + " (RepViT-M0.9: 7). "
    macro["msTable"] = "%\n" + "\n".join(lines) + "\n"
    gain = [v(m, "stanford_scale") - v(m, "stanford") for m, _, _ in MODELS if v(m, "stanford_scale") is not None]
    macro["gainMin"], macro["gainMax"] = num(min(gain)), num(max(gain))
    macro["gainStu"] = num(diff(A, "stanford_scale", "stanford"))
    macro["scaleDropStu"] = num(diff(A, "crc7k_six", "stanford_scale"))
    macro["stanDropStuAbs"] = num(diff(A, "crc7k_six", "stanford"))
    for k, tag in (("stanford", "Stan"), ("stanford_scale", "Scale"), ("tcga", "Tcga"), ("tcga_scale", "TcgaScale"), ("H2 occ25", "OccA"), ("H2 occ50", "OccB")):
        x = next((y for y in h if y["test"] == k), None)
        for w, c in (("Stu", "student"), ("Cnn", "cnn")):
            macro[f"ms{tag}{w}"] = PEND if x is None else f"{x[c]:.1f}"
        macro[f"ms{tag}N"] = PEND if x is None else str(x["pairs"])
        macro[f"ms{tag}Wins"] = PEND if x is None else str(x["wins"])
    ps = sorted(y["p"] for y in h if y["test"].startswith("H2"))
    macro["holmTwo"] = num(max(min(1, 2 * ps[0]), ps[1]), "{:.2f}") if len(ps) == 2 else PEND
    out = ROOT / "paper/revision/generated.tex"
    out.write_text("% Written by scripts/revision_tables.py; do not edit.\n"
                   "\\newcommand{\\pend}{\\textcolor{red}{[pending]}}\n"
                   + "".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in macro.items()))
    print(t.round(2).to_string(), "\n", pd.DataFrame(h).round(3).to_string())


if __name__ == "__main__":
    main()
