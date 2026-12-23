"""Recompute the manuscript's table values from the saved predictions and report every mismatch.

python scripts/check_numbers.py [--stain <stain dir>] [--out provenance/check_report.md]

Reads predictions/ (see predictions/README.md): fold0_seed1/<model>/f0_s1/{ext_preds,val_preds}.npz written by
train.py, and onnx/<name>/preds.npz written by evaluate.py. --stain is the unpacked release asset
stain_predictions_all.zip; without it the stain table is compared with the summary CSV. Exits with status 1 on a mismatch.
A cell matches when the recomputed value rounds to the printed one.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from sklearn import metrics as skm

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "MambaVision-T": "mambavision_t", "MambaVision-T2": "mambavision_t2", "MambaVision-S": "mambavision_s",
    "ConvNeXt V2-T": "convnextv2_t", "Swin-T": "swin_t", "EfficientViT-B1": "efficientvit_b1",
    "ResNet-50": "resnet50", "MobileNetV4-Conv-M": "mobilenetv4_m", "MobileNetV3-Small": "mobilenetv3_s",
    "MobileNetV3-S": "mobilenetv3_s", "MobileNetV4-Conv-S": "mobilenetv4_s", "MobileOne-S0": "mobileone_s0",
    "EfficientNet-Lite0": "efficientnet_lite0", "RepViT-M0.9": "repvit_m0_9", "FastViT-T8": "fastvit_t8",
    "MicroPathMamba-tiny (from scratch)": "micropathmamba_tiny", "MicroPathMamba-tiny (scratch)": "micropathmamba_tiny",
    "MicroPathMamba-CNN (no SSM)": "micropathmamba_cnn", "MicroPathMamba-CNN": "micropathmamba_cnn",
    "MicroPathMamba (no KD)": "micropathmamba", "MicroPathMamba (KD)": "micropathmamba_kd-mambavision_t",
    "MicroPathMamba, no KD": "micropathmamba", "MicroPathMamba, KD": "micropathmamba_kd-mambavision_t",
}
STUDENT = "micropathmamba_kd-mambavision_t"


def clean(s):
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\$\^\{[^}]*\}\$", "", s)
    return s.replace("$", "").replace("\\%", "").strip()


def rows(name):
    for line in (ROOT / "paper/tables" / f"{name}.tex").read_text().splitlines():
        if "&" in line:
            c = [clean(x) for x in line.replace("\\\\", "").split("&")]
            if c[0] in MODELS:
                yield MODELS[c[0]], c


def ece(p, y, bins=15):
    conf, pred, e = p.max(1), p.argmax(1), 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def brier(p, y):
    return float(((p - np.eye(9)[y]) ** 2).sum(1).mean())


def temp_scale(p, t):
    z = np.log(np.clip(p, 1e-12, 1)) / t
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class Report:
    def __init__(self):
        self.n, self.bad, self.skipped = {}, [], []

    def cell(self, table, model, column, printed, value):
        printed = printed.split()[0].replace(",", "")
        try:
            want = float(printed)
        except ValueError:
            return
        mant = printed.lower().split("e")[0]
        dec = len(mant.split(".")[1]) if "." in mant else 0
        scale = 10 ** int(printed.lower().split("e")[1]) if "e" in printed.lower() else 1
        self.n[table] = self.n.get(table, 0) + 1
        if abs(value - want) > 0.5 * 10 ** -dec * scale * 1.001:
            self.bad.append((table, model, column, printed, f"{value:.6g}"))


def check_interim(r, src):
    """tab:interim: panel (a) 3 folds x 3 seeds, panel (b) fold 0 x 3 seeds, against provenance/interim/final_grid_results.md."""
    text = (src / "interim" / "final_grid_results.md").read_text()
    def table(head):
        out = {}
        for line in text.split(head)[1].split("\n## ")[0].splitlines():
            c = [x.strip() for x in line.split("|")[1:-1]]
            if len(c) > 2 and re.match(r"[\d.]+$", c[1]):
                out[c[0]] = np.array([float(x) for x in c[1:]])
        return out
    grid, f0 = table("## Three folds x three seeds"), table("## Fold 0, seeds 1-3")
    int8 = {}
    if "## INT8" in text:
        for line in text.split("## INT8")[1].splitlines():
            c = [x.strip() for x in line.split("|")[1:-1]]
            if len(c) == 3 and c[0] not in ("Variant", "---"):
                int8[c[0]] = [float(x) if re.match(r"[\d.]+$", x) else None for x in c[1:]]
    printed = [[clean(x) for x in line.rstrip("\\ ").split("&")]
               for line in (ROOT / "paper/tables/interim_seeds.tex").read_text().splitlines()
               if line.count("&") == 8 and re.search(r"\d\.\d\d \$\\pm", line)]
    assert len(printed) == len(grid) + len(f0), "interim table and source have different row counts"
    ref_g, ref_f = next(iter(grid.values())), next(iter(f0.values()))
    for c, (name, v) in zip(printed[:len(grid)], grid.items()):
        for i in range(3):
            r.cell("interim_grid", name, f"fold {i}", c[3 + i], v[3 * i:3 * i + 3].mean() + 1e-9)
        mu, sd = c[6].split("\\pm")
        r.cell("interim_grid", name, "mean", mu, v.mean() + 1e-9)
        r.cell("interim_grid", name, "SD", sd, v.std(ddof=1) + 1e-9)
        if name != next(iter(grid)):
            r.cell("interim_grid", name, "delta", c[7].replace("+", ""), (v - ref_g).mean() + 1e-9)
    for c, (name, v) in zip(printed[len(grid):], f0.items()):
        for i, x in enumerate(c[5].split("/")):
            r.cell("interim_ablation", name, f"seed {i + 1}", x, v[i] + 1e-9)
        mu, sd = c[6].split("\\pm")
        r.cell("interim_ablation", name, "mean", mu, v.mean() + 1e-9)
        r.cell("interim_ablation", name, "SD", sd, v.std(ddof=1) + 1e-9)
        if name != next(iter(f0)):
            r.cell("interim_ablation", name, "delta", c[7].replace("+", ""), (v - ref_f).mean() + 1e-9)
        for col, val, what in ((3, int8.get(name, [None, None])[0], "INT8 decay FP"), (4, int8.get(name, [None, None])[1], "INT8 all")):
            if val is not None:
                r.cell("interim_ablation", name, what, c[col], val + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=ROOT / "predictions/fold0_seed1")
    ap.add_argument("--int8", default=ROOT / "predictions/onnx")
    ap.add_argument("--stain", help="folder with <model>/<condition>.npz and labels.npy")
    ap.add_argument("--out")
    a = ap.parse_args()
    ext, val, r = {}, {}, Report()
    for d in sorted(Path(a.runs).iterdir()):
        for store, f in ((ext, "ext_preds.npz"), (val, "val_preds.npz")):
            z = np.load(d / "f0_s1" / f)
            store[d.name] = (z["probs"].astype(np.float64), z["labels"])
    y = ext[STUDENT][1]
    assert all(np.array_equal(v[1], y) for v in ext.values()), "test sets differ between runs"
    T = {m: float(minimize_scalar(lambda t, m=m: nll(temp_scale(val[m][0], t), val[m][1]),
                                  bounds=(0.05, 20), method="bounded").x) for m in ext}
    acc = {m: 100 * (p.argmax(1) == y).mean() for m, (p, _) in ext.items()}
    f1 = {m: skm.f1_score(y, p.argmax(1), average="macro") for m, (p, _) in ext.items()}
    mcc = {m: skm.matthews_corrcoef(y, p.argmax(1)) for m, (p, _) in ext.items()}
    ok = {m: p.argmax(1) == y for m, (p, _) in ext.items()}

    def pvalue(m):
        b, c = int((ok[STUDENT] & ~ok[m]).sum()), int((~ok[STUDENT] & ok[m]).sum())
        return b, c, binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0

    others = [m for m in ext if m != STUDENT]
    raw = np.array([pvalue(m)[2] for m in others])
    adj, run = {}, 0.0
    for k, i in enumerate(np.argsort(raw)):
        run = max(run, (len(raw) - k) * raw[i])
        adj[others[i]] = min(1.0, run)

    for m, c in rows("tierA"):
        p = ext[m][0]
        v = val[m]
        for col, i, x in (("val acc", 3, 100 * (v[0].argmax(1) == v[1]).mean()), ("test acc", 4, acc[m]),
                          ("macro-F1", 5, f1[m]), ("MCC", 6, mcc[m]), ("ECE", 7, ece(p, y))):
            r.cell("tierA", m, col, c[i], x)
        if m != STUDENT:
            r.cell("tierA", m, "Holm p vs student", c[8], adj[m])
    for name in ("perclass",):
        for m, c in rows(name):
            per = skm.f1_score(y, ext[m][0].argmax(1), average=None)
            for i, x in enumerate(list(per) + [per.mean()]):
                r.cell(name, m, f"col {i + 1}", c[i + 1], x)
    for m, c in rows("external_per_class"):
        cm = skm.confusion_matrix(y, ext[m][0].argmax(1), labels=range(9))
        n, tp = len(y), np.diag(cm)
        sens, spec = tp / cm.sum(1), (n - cm.sum(0) - cm.sum(1) + tp) / (n - cm.sum(1))
        for i in range(9):
            a_, b_ = c[i + 1].split("/")
            r.cell("external_per_class", m, f"sens {i}", a_, 100 * sens[i])
            r.cell("external_per_class", m, f"spec {i}", b_, 100 * spec[i])
        r.cell("external_per_class", m, "macro-F1", c[10], 100 * f1[m])
    for m, c in rows("calibration"):
        p, q = ext[m][0], temp_scale(ext[m][0], T[m])
        for col, x in enumerate((T[m], ece(p, y), ece(q, y), nll(p, y), nll(q, y), brier(p, y), brier(q, y)), 1):
            r.cell("calibration", m, f"col {col}", c[col], x)
    for m, c in rows("supp_calibration"):
        p, q = ext[m][0], temp_scale(ext[m][0], T[m])
        for col, x in enumerate((100 * ece(p, y), 100 * ece(q, y), T[m], nll(p, y), nll(q, y), brier(p, y)), 1):
            r.cell("supp_calibration", m, f"col {col}", c[col], x)
    for m, c in rows("supp_full_metrics"):
        p, pred = ext[m][0], ext[m][0].argmax(1)
        vals = (acc[m], 100 * skm.balanced_accuracy_score(y, pred), f1[m], mcc[m], skm.cohen_kappa_score(y, pred),
                skm.roc_auc_score(y, p / p.sum(1, keepdims=True), multi_class="ovr"), 100 * ece(p, y),
                brier(p, y), nll(p, y))
        for col, x in enumerate(vals, 1):
            r.cell("supp_full_metrics", m, f"col {col}", c[col], x)
    for m, c in rows("selective"):
        p = ext[m][0]
        srt = (p.argmax(1) == y)[np.argsort(-p.max(1))]
        cum = np.cumsum(srt) / np.arange(1, len(y) + 1)
        for col, cov in enumerate((1.0, 0.95, 0.9, 0.8), 1):
            r.cell("selective", m, f"{cov:.0%}", c[col], 100 * cum[int(round(cov * len(y))) - 1])
        r.cell("selective", m, "AURC", c[5], float(np.mean(1 - cum)))
    for m, c in rows("supp_stats_vs_student"):
        b, cc, pv = pvalue(m)
        r.cell("supp_stats_vs_student", m, "delta acc", c[1], acc[m] - acc[STUDENT])
        r.cell("supp_stats_vs_student", m, "McNemar p", c[4], pv)
        r.cell("supp_stats_vs_student", m, "b", c[3].split("/")[0], b)
        r.cell("supp_stats_vs_student", m, "c", c[3].split("/")[1], cc)
    sp = ext[STUDENT][0].argmax(1)
    cm = skm.confusion_matrix(y, sp, labels=range(9))
    for line in (ROOT / "paper/tables/supp_student_per_class.tex").read_text().splitlines():
        hit = re.search(r"\((\w+)\) &", line)
        if hit:
            c = [clean(x) for x in line.replace("\\\\", "").split("&")]
            i = "ADI BACK DEB LYM MUC MUS NORM STR TUM".split().index(hit[1])
            tp = cm[i, i]
            prec, rec = tp / cm[:, i].sum(), tp / cm[i].sum()
            r.cell("supp_student_per_class", STUDENT, f"{hit[1]} n", c[1], cm[i].sum())
            r.cell("supp_student_per_class", STUDENT, f"{hit[1]} precision", c[2], 100 * prec)
            r.cell("supp_student_per_class", STUDENT, f"{hit[1]} recall", c[3], 100 * rec)
            r.cell("supp_student_per_class", STUDENT, f"{hit[1]} F1", c[5], 100 * 2 * prec * rec / (prec + rec))

    # INT8 tables: ONNX Runtime predictions
    def onnx(name):
        f = Path(a.int8) / name / "preds.npz"
        if not f.exists():
            return None
        z = np.load(f)
        return z["probs"].argmax(1), z["labels"]

    def onnx_probs(name):
        p = np.load(Path(a.int8) / name / "preds.npz")["probs"].astype(np.float64)
        return p / p.sum(1, keepdims=True)

    def names(m):
        if m == "micropathmamba":
            return "micropathmamba_fp32", "student_nokd_int8"
        if m == STUDENT:
            return f"{STUDENT}_fp32", "student_int8"
        return f"{m}_fp32", f"{m}_int8"

    for table in ("tierC", "supp_int8"):
        for m, c in rows(table):
            fp, q = (onnx(n) for n in names(m))
            if fp is None or q is None:
                r.skipped.append(f"{table}: {m} (no prediction file)")
                continue
            a_fp = acc[m] if table == "supp_int8" else 100 * (fp[0] == fp[1]).mean()
            a_q = 100 * (q[0] == q[1]).mean()
            r.cell(table, m, "FP32 acc", c[1], a_fp)
            r.cell(table, m, "INT8 acc", c[2], a_q)
            r.cell(table, m, "delta", c[3], a_q - a_fp)
            if table == "supp_int8":
                r.cell(table, m, "INT8 F1", c[4], skm.f1_score(y, q[0], average="macro"))
                r.cell(table, m, "INT8 MCC", c[5], skm.matthews_corrcoef(y, q[0]))
                r.cell(table, m, "agreement", c[6], 100 * (ext[m][0].argmax(1) == q[0]).mean())
            else:
                r.cell(table, m, "INT8 MCC", c[4], skm.matthews_corrcoef(y, q[0]))
                r.cell(table, m, "INT8 AUC", c[5], skm.roc_auc_score(y, onnx_probs(names(m)[1]), multi_class="ovr"))
    for line in (ROOT / "paper/tables/tierC.tex").read_text().splitlines():
        if "all-INT8 decay" in line:                 # not in MODELS: these graphs have their own files
            c = [clean(x) for x in line.replace("\\\\", "").split("&")]
            m, qn = ("micropathmamba", "student_nokd_int8_npudecay") if "no KD" in c[0] else (STUDENT, "student_int8_npudecay")
            fp, q = onnx(f"{m}_lin_fp32"), onnx(qn)
            a_fp, a_q = 100 * (fp[0] == fp[1]).mean(), 100 * (q[0] == q[1]).mean()
            for col, x in ((1, a_fp), (2, a_q), (3, a_q - a_fp), (4, skm.matthews_corrcoef(y, q[0])),
                           (5, skm.roc_auc_score(y, onnx_probs(qn), multi_class="ovr"))):
                r.cell("tierC", qn, f"col {col}", c[col], x)
    for m, c in rows("tierC_fairq"):
        fp, q = (onnx(n) for n in names(m))
        best = q if "MinMax" in c[4] else onnx(f"{m}_int8_best")     # MinMax picks have no separate file
        if best is None:
            r.bad.append(("tierC_fairq", m, "prediction file", c[5], "missing"))
            continue
        a_fp, a_q, a_b = (100 * (p == t).mean() for p, t in (fp, q, best))
        for col, x in ((1, a_fp), (2, a_q), (3, a_q - a_fp), (5, a_b), (6, a_b - a_fp), (7, skm.matthews_corrcoef(y, best[0]))):
            r.cell("tierC_fairq", m, f"col {col}", c[col], x)

    # parameters, GMACs, graph size
    src = ROOT / "provenance"
    with open(src / "complexity/model_complexity.csv") as fh:
        cx = {x["model"]: x for x in csv.DictReader(fh)}
    for m, c in rows("tierA"):
        if m in cx:                                  # MambaVision: values of the original authors, not recomputed
            r.cell("tierA_complexity", m, "params", c[1], float(cx[m]["params_M"]))
            r.cell("tierA_complexity", m, "GMACs", c[2], float(cx[m]["gmacs"]))
    for m, c in rows("supp_model_complexity"):
        for col, k in ((1, "params_M"), (2, "gmacs"), (3, "onnx_nodes")):
            if cx[m][k]:
                r.cell("supp_model_complexity", m, k, c[col], float(cx[m][k]))

    # compiler analysis
    with open(ROOT / "stm32/tierB_analyze/tierB_int8_small.csv") as fh:
        tb = {x["model"][:-len("_int8")]: x for x in csv.DictReader(fh)}
    for m, c in rows("tierB"):
        if m in tb:
            for col, k in ((2, "weights_MB"), (3, "activations_MB"), (5, "npu_epochs_pct")):
                r.cell("tierB", m, k, c[col], float(tb[m][k]))

    # stain table against the robustness summary
    with open(src / "stain" / "stain_robustness_dF1_wide.csv") as fh:
        stain = {x["model"]: x for x in csv.DictReader(fh)}
    keys = ["clean_macro_f1", "hed_0.01", "hed_0.02", "hed_0.04", "hsv", "jpeg_q50", "jpeg_q30", "blur_s1.0",
            "zoom_1.75", "mean_drop"]
    for m, c in rows("stain_robustness"):
        for i, k in enumerate(keys, 1):
            r.cell("stain_robustness", m, k, c[i], float(stain[m][k]))
    if a.stain:                                      # and that summary against the per-image predictions
        ys = np.load(Path(a.stain) / "labels.npy")
        mf = lambda m, k: 100 * skm.f1_score(ys, np.load(Path(a.stain) / m / f"{k}.npz")["probs"].argmax(1), average="macro")  # noqa: E731, E501
        for m, x in stain.items():
            base_f1 = mf(m, "clean")
            r.cell("stain_summary", m, "clean", x["clean_macro_f1"], base_f1)
            for k in keys[1:-1]:
                r.cell("stain_summary", m, k, x[k], mf(m, k) - base_f1)

    # board latency against the pooled Model Bench sessions
    with open(src / "board" / "baselines_trained_pooled_2026-12-20.csv") as fh:
        base = {x["model"]: x for x in csv.DictReader(fh)}
    with open(src / "board/archonly_modelbench_2026-12-19.csv") as fh:
        arch = {x["model"].replace("-S", "-Conv-S").replace("-M", "-Conv-M") if "V4" in x["model"] else x["model"]: x
                for x in csv.DictReader(fh)}
    alias = {"MobileNetV3-Small": "MobileNetV3-S", "MicroPathMamba-CNN (no SSM)": "MicroPathMamba-CNN (ablation)",
             "MicroPathMamba (all-INT8 decay)": "MicroPathMamba"}
    pooled = json.loads((ROOT / "stm32/board_repeated/pooled_latency.json").read_text())
    for line in (ROOT / "paper/tables/tierC_board.tex").read_text().splitlines():
        if "&" not in line:
            continue
        c = [clean(x).replace("\\,", "").replace("\\", "") for x in line.split("&")]
        name = re.sub(r"\^\{.*?\}", "", c[0]).strip()
        x = arch.get(alias.get(name, name))
        if x and "&" in line and re.match(r"[\d.]+", c[2]):
            r.cell("tierC_board", name, "arch-only latency", re.match(r"[\d.]+", c[2])[0], float(x["latency_ms"]))
        b = base.get(name) or base.get(name.replace("MicroPathMamba-CNN (no SSM)", "MicroPathMamba-CNN"))
        if b is None and name.startswith("MicroPathMamba ("):
            tag = "all-INT8" if "all-INT8" in name else "FP32 decay"
            x = next((x for x in pooled if tag in x["config"]), None)
            b = x and dict(mean_ms=x["mean_ms"])
        if b is None:
            continue
        r.cell("tierC_board", name, "latency ms", c[1].split("\\pm")[0], float(b["mean_ms"]))
        for col, k in ((3, "flash_kb"), (4, "ram_kb")):
            if k in b:
                r.cell("tierC_board", name, k, c[col], float(b[k]))

    # multi-fold / multi-seed table (tab:interim) against the per-run source file
    check_interim(r, src)

    text = ["# Recomputation check", "",
            "Written by `scripts/check_numbers.py`. A cell matches when the recomputed value rounds to the printed one.",
            "", "| Table | Cells checked | Mismatches |", "|---|---|---|"]
    text += [f"| {t} | {n} | {sum(b[0] == t for b in r.bad)} |" for t, n in r.n.items()]
    if r.bad:
        text += ["", "| Table | Model | Column | Printed | Recomputed |", "|---|---|---|---|---|"]
        text += ["| " + " | ".join(b) + " |" for b in r.bad]
    if r.skipped:
        text += ["", "Not checked: " + "; ".join(r.skipped) + "."]
    out = "\n".join(text) + "\n"
    print(out)
    if a.out:
        Path(a.out).write_text(out)
    sys.exit(1 if r.bad else 0)


if __name__ == "__main__":
    main()
