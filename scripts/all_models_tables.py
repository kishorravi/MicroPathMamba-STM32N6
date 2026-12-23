"""Tables, macros and confusion figures of the second-centre test of all trained models.

python scripts/all_models_tables.py --json all_models.json [colab_all_models.json ...] --metrics provenance/second_centre
Input: the files of scripts/second_centre_all.py. Later files add models or views; a result that exists twice must agree.
Writes paper/revision/generated_all.tex, provenance/second_centre/all_models{.json,_summary.csv,_per_class.csv} and paper/revision/confusion_*.pdf.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import CLASSES  # noqa: E402

SIX = ["ADI", "LYM", "MUC", "MUS", "NORM", "TUM"]
GROUPS = [
    [("mambavision_t", "MambaVision-T"), ("mambavision_t2", "MambaVision-T2"), ("mambavision_s", "MambaVision-S"),
     ("swin_t", "Swin-T"), ("efficientvit_b1", "EfficientViT-B1")],
    [("convnextv2_t", "ConvNeXt V2-T"), ("resnet50", "ResNet-50"), ("mobilenetv4_m", "MobileNetV4-Conv-M")],
    [("efficientnet_lite0", "EfficientNet-Lite0"), ("mobilenetv4_s", "MobileNetV4-Conv-S"), ("repvit_m0_9", "RepViT-M0.9"),
     ("fastvit_t8", "FastViT-T8"), ("mobilenetv3_s", "MobileNetV3-Small"), ("mobileone_s0", "MobileOne-S0")],
    [("micropathmamba_cnn", "MicroPathMamba-CNN (no SSM)"), ("micropathmamba", "\\textbf{MicroPathMamba} (no KD)"),
     ("micropathmamba_kd-mambavision_t", "MicroPathMamba (KD)"), ("micropathmamba_tiny", "MicroPathMamba-tiny")]]
MODELS = [m for g in GROUPS for m in g]
INT8 = {"efficientnet_lite0": "efficientnet_lite0_int8", "mobilenetv4_s": "mobilenetv4_s_int8_best", "repvit_m0_9": "repvit_m0_9_int8_best",
        "fastvit_t8": "fastvit_t8_int8_best", "mobilenetv3_s": "mobilenetv3_s_int8_best", "mobileone_s0": "mobileone_s0_int8_best",
        "micropathmamba_cnn": "micropathmamba_cnn_int8", "micropathmamba": "student_nokd_int8", "micropathmamba_kd-mambavision_t": "student_int8"}
CONDITIONS = [("stanford", "resize", "Stanford, original scale"), ("stanford", "scale", "Stanford, training scale"),
              ("tcga", "resize", "TCGA, original scale"), ("tcga", "scale", "TCGA, estimated training scale")]


def signed(v):
    return f"{v:+.1f}".replace("-", "$-$").replace("+", "$+$")


def source_f1(m):
    """Macro-F1 on the same six classes of CRC-VAL-HE-7K, predictions over all nine classes."""
    f = ROOT / "predictions" / "fold0_seed1" / m / "f0_s1" / "ext_preds.npz"
    if not f.exists():
        return None
    z = np.load(f)
    y, q = z["labels"].astype(int), z["probs"].argmax(1)
    rows = [CLASSES.index(c) for c in SIX]
    keep = np.isin(y, rows)
    c = np.bincount(y[keep] * 9 + q[keep], minlength=81).reshape(9, 9)
    return 100 * np.mean((2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1))[rows])


def merge(files):
    out = {}
    for f in files:
        for s, models in json.loads(Path(f).read_text()).items():
            for m, r in models.items():
                old = out.setdefault(s, {}).setdefault(m, {})
                for k, v in r.items():
                    if k in old and k != "change" and abs(old[k]["macro_f1"] - v["macro_f1"]) > 0.05:
                        raise SystemExit(f"{f}: {s}/{m}/{k} differs from an earlier file")
                    old.setdefault(k, v)
    return out


def get(r, s, m, view):
    return r.get(s, {}).get(m, {}).get(view)


def rows(line):
    return "\\midrule\n".join("".join(line(*m) + " \\\\\n" for m in g) for g in GROUPS)


def macro(name, body):
    return f"\\newcommand{{\\{name}}}{{%\n{body}}}\n"


KEYS = {"mambavision_t": "Mvt", "mambavision_t2": "Mvtt", "mambavision_s": "Mvs", "swin_t": "Swin", "efficientvit_b1": "Evit", "convnextv2_t": "Cnx",
        "resnet50": "Res", "mobilenetv4_m": "Mnm", "efficientnet_lite0": "Efl", "mobilenetv4_s": "Mns", "repvit_m0_9": "Rep", "fastvit_t8": "Fast",
        "mobilenetv3_s": "Mnthree", "mobileone_s0": "One", "micropathmamba_cnn": "Cnn", "micropathmamba": "Stu", "micropathmamba_kd-mambavision_t": "Kd",
        "micropathmamba_tiny": "Tiny"}


def facts(r, src):
    """Macros for the text: values per model (amStanOrigMvt, ...), ranges over the models and mean gains per family."""
    out = {}
    families = {"Mv": [m for m, _ in GROUPS[0][:3]], "Light": [m for m, _ in GROUPS[2]], "Large": [m for m, _ in GROUPS[0][3:] + GROUPS[1]]}
    for s, short in [("stanford", "Stan"), ("tcga", "Tcga")]:
        o = {m: get(r, s, m, "resize")["macro_f1"] for m, _ in MODELS if get(r, s, m, "resize")}
        n = {m: get(r, s, m, "scale")["macro_f1"] for m, _ in MODELS if get(r, s, m, "scale")}
        both = [m for m in o if m in n]
        share = {m: 100 * (n[m] - o[m]) / (src[m] - o[m]) for m in both}
        out |= {f"{short}Tested": str(len(o)), f"{short}Matched": str(len(both))}
        for k, v, f in [("Loss", [src[m] - o[m] for m in o], ".1f"), ("Gain", [n[m] - o[m] for m in both], ".1f"),
                        ("Left", [src[m] - n[m] for m in both], ".1f"), ("Share", list(share.values()), ".0f")]:
            out |= {f"{short}{k}Min": format(min(v), f), f"{short}{k}Max": format(max(v), f)}
        for m in o:
            out[f"{short}Orig{KEYS[m]}"] = f"{o[m]:.1f}"
            if m in n:
                out |= {f"{short}New{KEYS[m]}": f"{n[m]:.1f}", f"{short}Gain{KEYS[m]}": f"{n[m] - o[m]:.1f}", f"{short}Share{KEYS[m]}": f"{share[m]:.0f}"}
        for k, ms in families.items():
            ms = [m for m in ms if m in both]
            if ms:
                out[f"{short}Mean{k}"] = f"{np.mean([n[m] - o[m] for m in ms]):.1f}"
    return "".join(f"\\newcommand{{\\am{k}}}{{{v}}}\n" for k, v in out.items())


def confusion_figures(r, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 6, "pdf.fonttype": 42})
    for s, v, title in CONDITIONS:
        have = [(m, n) for m, n in MODELS if get(r, s, m, v)]
        if not have:
            continue
        fig, ax = plt.subplots(5, 4, figsize=(7.1, 8.6), layout="constrained")
        for a in ax.flat[len(have):]:
            a.axis("off")
        for i, (a, (m, n)) in enumerate(zip(ax.flat, have)):
            c = np.array(get(r, s, m, v)["confusion"], float)
            p = 100 * c / c.sum(1, keepdims=True)
            a.imshow(p, cmap="Blues", vmin=0, vmax=100, aspect="auto")
            for (j, k), x in np.ndenumerate(p):
                if x >= 0.5:
                    a.text(k, j, f"{x:.0f}", ha="center", va="center", fontsize=5, color="white" if x > 55 else "black")
            a.set_title(n.replace("\\textbf{", "").replace("}", ""), fontsize=6.5)
            a.set_xticks(range(9), CLASSES, rotation=90, fontsize=5)
            a.set_yticks(range(6), SIX if i % 4 == 0 else [""] * 6, fontsize=5)
            a.tick_params(length=0)
        fig.supxlabel("Predicted class", fontsize=7)
        fig.supylabel("True class", fontsize=7)
        fig.savefig(out / f"confusion_{s}_{v}.pdf")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", nargs="+", required=True)
    ap.add_argument("--metrics", type=Path, default=ROOT / "provenance" / "second_centre")
    ap.add_argument("--tex", type=Path, default=ROOT / "paper" / "revision")
    a = ap.parse_args()
    r = merge(a.json)
    src = {m: source_f1(m) for m, _ in MODELS}

    def num(s, m, v, ci=False):
        d = get(r, s, m, v)
        if not d:
            return "--"
        return f"{d['macro_f1']:.1f}" + (f" ({d['ci'][0]:.1f}--{d['ci'][1]:.1f})" if ci else "")

    def loss(s, m, v="resize"):
        d = get(r, s, m, v)
        return signed(d["macro_f1"] - src[m]) if d and src[m] else "--"

    def gain(s, m):
        c = r.get(s, {}).get(m, {}).get("change")
        return f"{signed(c[0])} ({signed(c[1])} to {signed(c[2])})" if c else "--"

    def q(s, m, v):
        x, y = get(r, s, m, v), get(r, s, INT8.get(m), v)
        return f"{y['macro_f1']:.1f} & {signed(y['macro_f1'] - x['macro_f1'])}" if x and y else "-- & --"

    six = lambda m: f"{src[m]:.1f}" if src[m] else "--"  # noqa: E731
    t = "% Written by scripts/all_models_tables.py; do not edit.\n"
    t += macro("amPrimary", rows(lambda m, n: " & ".join([n, six(m), num("stanford", m, "resize", True), loss("stanford", m),
                                                       num("tcga", m, "resize", True), loss("tcga", m)])))
    t += macro("amScale", rows(lambda m, n: " & ".join([n, num("stanford", m, "scale"), gain("stanford", m), loss("stanford", m, "scale")])))
    t += macro("amScaleTcga", rows(lambda m, n: " & ".join([n, num("tcga", m, "scale"), gain("tcga", m), loss("tcga", m, "scale")])))
    t += macro("amInt", "".join(" & ".join([n] + [q(s, m, v) for s, v, _ in CONDITIONS]) + " \\\\\n" for m, n in MODELS if m in INT8))
    per = []
    for s, v, _ in CONDITIONS:
        def pc(m, n, s=s, v=v):
            d = get(r, s, m, v)
            return " & ".join([n] + ([f"{x:.0f}" for x in d["precision"] + d["recall"]] if d else ["--"] * 12))
        body = rows(pc) + "\\midrule\n" + "".join(pc(INT8[m], n + ", INT8") + " \\\\\n" for m, n in MODELS if m in INT8)
        t += macro("am" + s.capitalize() + ("Orig" if v == "resize" else "Train"), body)
    t += facts(r, src)
    (a.tex / "generated_all.tex").write_text(t)

    summary = []
    for s in r:
        for m, d in r[s].items():
            for v in ("resize", "scale"):
                if v not in d:
                    continue
                e = d[v]
                c = d.get("change", [None] * 3)
                summary.append([s, v, m, e["n"], e["macro_f1"], *e["ci"], e["accuracy"], src.get(m), *(c if v == "scale" else [None] * 3)])
                per += [[s, v, m, k, e["precision"][i], e["recall"][i], *e["confusion"][i]] for i, k in enumerate(SIX)]
    a.metrics.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary, columns=["set", "view", "model", "tiles", "macro_f1", "lo", "hi", "accuracy", "crc7k_six_class_macro_f1",
                                   "scale_change", "scale_change_lo", "scale_change_hi"]).round(3).to_csv(a.metrics / "all_models_summary.csv", index=False)
    pd.DataFrame(per, columns=["set", "view", "model", "class", "precision", "recall", *[f"predicted_{c}" for c in CLASSES]]).to_csv(
        a.metrics / "all_models_per_class.csv", index=False)
    (a.metrics / "all_models.json").write_text(json.dumps(r, separators=(",", ":")))
    confusion_figures(r, a.tex)


if __name__ == "__main__":
    main()
