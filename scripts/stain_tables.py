"""Write paper/tables/supp_stain_robustness.tex and supp_external_per_class.tex from results.

python scripts/stain_tables.py --stain results/stain --runs runs --out paper/tables
"""
import argparse, csv, glob
from pathlib import Path
import numpy as np

NAMES = {
    "mambavision_t": "MambaVision-T", "convnextv2_t": "ConvNeXt V2-T", "repvit_m0_9": "RepViT-M0.9",
    "mobilenetv4_s": "MobileNetV4-Conv-S", "efficientnet_lite0": "EfficientNet-Lite0", "mobilenetv3_s": "MobileNetV3-S",
    "fastvit_t8": "FastViT-T8", "mobileone_s0": "MobileOne-S0", "micropathmamba_cnn": "MicroPathMamba-CNN (no SSM)",
    "micropathmamba": "MicroPathMamba (no KD)", "micropathmamba_kd-mambavision_t": "MicroPathMamba (KD)",
    "student_nokd_int8": "\\quad INT8, FP32 decay (no KD)", "student_nokd_int8_npudecay": "\\quad INT8, all-INT8 decay (no KD)",
}
ORDER = list(NAMES)
CONDS = ["hed_0.01", "hed_0.02", "hed_0.04", "hsv", "jpeg_q50", "jpeg_q30", "blur_s1.0", "zoom_1.75"]
HEAD = ["HED .01", "HED .02", "HED .04", "HSV", "JPEG 50", "JPEG 30", "Blur", "Zoom"]
C = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


def stain_table(src, out):
    rows = {r[0]: r for r in csv.reader(open(Path(src) / "stain_robustness_dF1_wide.csv"))}
    hdr = rows.pop("model")
    L = ["\\begin{tabular}{l r " + "r" * len(CONDS) + " r}", "\\toprule",
         "Model & Clean & " + " & ".join(HEAD) + " & Mean \\\\", "\\midrule"]
    for m in ORDER:
        if m not in rows: continue
        r = dict(zip(hdr, rows[m]))
        L.append(f"{NAMES[m]} & {float(r['clean_macro_f1']):.1f} & " +
                 " & ".join(f"{float(r[c]):+.1f}" for c in CONDS) + f" & {float(r['mean_drop']):+.1f} \\\\")
        if m == "micropathmamba_kd-mambavision_t": L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    (Path(out) / "supp_stain_robustness.tex").write_text("\n".join(L) + "\n")


def per_class_table(runs, out):
    L = ["\\begin{tabular}{l " + "c" * 9 + " r}", "\\toprule",
         "Model & " + " & ".join(C) + " & Macro-F1 \\\\", "\\midrule"]
    for m in ORDER[:11]:
        f = Path(runs) / m / "f0_s1" / "ext_preds.npz"
        if not f.exists(): continue
        d = np.load(f); y = d["labels"]; p = d["probs"].argmax(1); n = len(y)
        cm = np.zeros((9, 9), int); np.add.at(cm, (y, p), 1); tp = np.diag(cm)
        sens = tp / cm.sum(1); spec = (n - cm.sum(0) - cm.sum(1) + tp) / (n - cm.sum(1))
        f1 = 2 * tp / (cm.sum(0) + cm.sum(1))
        L.append(f"{NAMES[m]} & " + " & ".join(f"{100*s:.1f}/{100*q:.1f}" for s, q in zip(sens, spec)) + f" & {100*f1.mean():.1f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (Path(out) / "supp_external_per_class.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stain"); ap.add_argument("--runs"); ap.add_argument("--out", default="paper/tables")
    a = ap.parse_args()
    if a.stain: stain_table(a.stain, a.out)
    if a.runs: per_class_table(a.runs, a.out)
