"""Every result figure, statistical test and supplementary table for the paper, from the run outputs.

Reads (whatever exists; anything missing is skipped with a note, so run it after every phase)
  $RUNS/<model>/f<fold>_s<seed>/{metrics.json, ext_preds.npz, val_preds.npz, history.csv}   train.py
  results/complexity.csv                                                                   complexity.py
  results/<name>_int8/preds.npz, results/student_int8*/preds.npz                            evaluate.py --onnx
  results/stm32_measurements.json                                                          you, from the board
Writes
  paper/figures/*.pdf|png      vector + 300 dpi raster, one file per figure (FIGURES.md lists captions)
  paper/tables/supp_*.tex      supplementary LaTeX tables
  results/analysis/*.csv|json  the numbers behind every figure, and all statistical tests

python scripts/make_figures.py --runs runs --results results
python scripts/make_figures.py --demo          # synthetic runs_demo/ (make_demo_runs.py) -> figures_demo/
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst
from scipy.optimize import minimize_scalar
from sklearn import metrics as skm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
from figstyle import CLASSES, plt  # noqa: E402

RNG = np.random.default_rng(0)
LIGHT = ["mobilenetv3_s", "mobilenetv4_s", "mobileone_s0", "efficientnet_lite0", "repvit_m0_9", "fastvit_t8"]
ABLATIONS = ["micropathmamba_tiny", "micropathmamba_cnn", "micropathmamba", "micropathmamba_w15"]
ORDER = ["vmamba_t", "mambavision_t", "mambavision_t2", "mambavision_s", "convnextv2_t", "swin_t",
         "efficientvit_b1", "resnet50", "mobilenetv4_m", *LIGHT, *ABLATIONS]


# ============================================================ metrics
def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def metric_set(p, y):
    pred = p.argmax(1)
    oh = np.eye(9)[y]
    return dict(
        accuracy=skm.accuracy_score(y, pred), balanced_accuracy=skm.balanced_accuracy_score(y, pred),
        f1_macro=skm.f1_score(y, pred, average="macro", zero_division=0), mcc=skm.matthews_corrcoef(y, pred),
        kappa=skm.cohen_kappa_score(y, pred), auc_macro=skm.roc_auc_score(y, p, multi_class="ovr", average="macro"),
        ece=ece(p, y), brier=float(((p - oh) ** 2).sum(1).mean()),
        nll=float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()))


def temp_scale(p, T):
    z = np.log(np.clip(p, 1e-12, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(p, y):
    f = lambda T: -np.log(np.clip(temp_scale(p, T)[np.arange(len(y)), y], 1e-12, 1)).mean()  # noqa: E731
    return float(minimize_scalar(f, bounds=(0.05, 20), method="bounded").x)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def mcnemar(a_ok, b_ok):
    b = int((a_ok & ~b_ok).sum()); c = int((~a_ok & b_ok).sum())
    return b, c, (sst.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0)


def boot_ci(fn, n, B=2000):
    vals = [fn(RNG.integers(0, n, n)) for _ in range(B)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def risk_coverage(p, y):
    conf = p.max(1); ok = (p.argmax(1) == y)[np.argsort(-conf)]
    cov = np.arange(1, len(y) + 1) / len(y)
    acc = np.cumsum(ok) / np.arange(1, len(y) + 1)
    return cov, acc, float(np.mean(1 - acc))          # AURC (lower is better)


# ============================================================ loading
class Store:
    def __init__(self, runs: Path, results: Path):
        self.runs, self.res = runs, results
        self.m: dict[str, dict[str, dict]] = {}
        for mf in sorted(runs.glob("*/f*_s*/metrics.json")):
            model, run = mf.parts[-3], mf.parts[-2]
            d = {"dir": mf.parent, "json": json.loads(mf.read_text())}
            self.m.setdefault(model, {})[run] = d
        kd = sorted(m for m in self.m if m.startswith("micropathmamba_kd-"))
        self.student = kd[0] if kd else None
        teach = [t for t in fs.MAMBA_TEACHERS if t in self.m]
        self.teacher = max(teach, key=lambda t: self.mean(t, "external_7k", "accuracy")) if teach else None
        self.cx = pd.read_csv(results / "complexity.csv").set_index("model") if (results / "complexity.csv").exists() else pd.DataFrame()
        sp = results / "stm32_measurements.json"
        self.st = json.loads(sp.read_text()) if sp.exists() else {}
        self._cache = {}

    def models(self, subset=None):
        order = (subset or ORDER) + ([self.student] if self.student and subset is None else [])
        extra = sorted(m for m in self.m if m not in order and subset is None and m != self.student)
        return [m for m in order + extra if m in self.m]

    def vals(self, model, part, key):
        return np.array([r["json"][part][key] for r in self.m.get(model, {}).values()
                         if part in r["json"] and key in r["json"][part]], float)

    def mean(self, model, part, key):
        v = self.vals(model, part, key)
        return float(v.mean()) if len(v) else np.nan

    def preds(self, model, run=None, kind="ext"):
        runs = self.m.get(model, {})
        if not runs:
            return None
        run = run or ("f0_s1" if "f0_s1" in runs else sorted(runs)[0])
        if run not in runs:
            return None
        k = (model, run, kind)
        if k not in self._cache:
            f = runs[run]["dir"] / f"{kind}_preds.npz"
            self._cache[k] = (lambda d: (d["probs"].astype(np.float64), d["labels"].astype(int)))(np.load(f)) if f.exists() else None
        return self._cache[k]

    def all_preds(self, model, kind="ext"):
        return {r: self.preds(model, r, kind) for r in sorted(self.m.get(model, {})) if self.preds(model, r, kind) is not None}

    def history(self, model):
        return [pd.read_csv(r["dir"] / "history.csv") for r in self.m.get(model, {}).values() if (r["dir"] / "history.csv").exists()]

    def int8(self, folder):
        f = self.res / folder / "preds.npz"
        if not f.exists():
            return None
        d = np.load(f)
        return d["probs"].astype(np.float64), d["labels"].astype(int)


# ============================================================ figure helpers
def need(cond, why):
    if not cond:
        raise SkipFig(why)


class SkipFig(Exception):
    pass


def panel_label(ax, s):
    """Bold panel letter. With a title, the letter joins the (left-aligned) title so the two never collide."""
    t = ax.get_title()
    if t:
        ax.set_title(r"$\bf{" + s + "}$   " + t, loc="left", fontsize=8.5); ax.set_title("")
        return
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")


LSTYLES = ["-", "--", "-.", (0, (1, 1)), (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1))]


def key_models(S, k=4):
    """Student, best Mamba teacher, best light baseline, best large baseline."""
    out = [S.student, S.teacher]
    light = [m for m in LIGHT if m in S.m]
    if light:
        out.append(max(light, key=lambda m: S.mean(m, "external_7k", "accuracy")))
    big = [m for m in ["convnextv2_t", "swin_t", "efficientvit_b1", "resnet50", "mobilenetv4_m"] if m in S.m]
    if big:
        out.append(max(big, key=lambda m: S.mean(m, "external_7k", "accuracy")))
    return [m for m in dict.fromkeys(out) if m][:k]


# ============================================================ figures
def fig_dataset(S, out, idx, A):
    m = next((m for m in S.m if len(S.all_preds(m, "val")) >= 3), None)
    ext = S.preds(S.student or next(iter(S.m)))
    need(ext is not None, "no ext_preds.npz")
    tr = None
    if m:
        vs = S.all_preds(m, "val")
        folds = {r[:2]: p[1] for r, p in vs.items()}
        tr = np.bincount(np.concatenate(list(folds.values())), minlength=9) if len(folds) >= 3 else None
    trlab = "NCT-CRC-HE-100K"
    if tr is None:                                  # folds are stratified, so one validation fold has the shares of the full set
        m1 = next((m for m in S.m if S.all_preds(m, "val")), None)
        if m1:
            tr = np.bincount(next(iter(S.all_preds(m1, "val").values()))[1], minlength=9); trlab += ", one stratified fold"
    ec = np.bincount(ext[1], minlength=9)
    fig, ax = plt.subplots(figsize=(fs.SINGLE, 2.4))
    x = np.arange(9); w = 0.38
    if tr is not None:
        ax.bar(x - w / 2, tr / tr.sum() * 100, w, color="#257de0", label=f"{trlab} (n={tr.sum():,})")
    ax.bar(x + (w / 2 if tr is not None else 0), ec / ec.sum() * 100, w, color="#f47230", label=f"CRC-VAL-HE-7K (n={ec.sum():,})")
    ax.set_xticks(x, CLASSES, rotation=45); ax.set_ylabel("Share of patches (%)"); ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=6)
    ax.grid(axis="x", visible=False)
    pd.DataFrame({"class": CLASSES, "train_100k": tr if tr is not None else np.nan, "ext_7k": ec}).to_csv(A / "class_distribution.csv", index=False)
    fs.save(fig, out, "fig01_class_distribution", idx, "Class distribution of the internal (NCT-CRC-HE-100K) and external (CRC-VAL-HE-7K) sets; the external set is imbalanced, so balanced accuracy and macro-F1 are reported alongside accuracy.")


def fig_tierA(S, out, idx, A):
    ms = S.models()
    need(ms, "no runs")
    ms = sorted(ms, key=lambda m: np.nan_to_num(S.mean(m, "external_7k", "accuracy"), nan=-1))
    fig, axes = plt.subplots(1, 3, figsize=(fs.DOUBLE, 0.24 * len(ms) + 0.8), sharey=True)
    for ax, (key, lab, k) in zip(axes, [("accuracy", "External accuracy (%)", 100), ("f1_macro", "External macro-F1", 1),
                                        ("mcc", "External MCC", 1)]):
        for i, m in enumerate(ms):
            v = S.vals(m, "external_7k", key) * k
            if not len(v):
                continue
            ax.scatter(v, np.full(len(v), i) + RNG.uniform(-.12, .12, len(v)), s=6, color=fs.color(m), alpha=.45, lw=0)
            sd = v.std(ddof=1) if len(v) > 1 else 0
            ax.errorbar(v.mean(), i, xerr=sd, fmt=fs.marker(m), color=fs.color(m), ms=6 if fs.marker(m) != "*" else 9,
                        mec="white", mew=.6, capsize=2, lw=1)
        ax.set_xlabel(lab); ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(ms)), [f"{fs.label(m)}  (n={len(S.vals(m, 'external_7k', 'accuracy'))})" for m in ms])
    for i, ax in enumerate(axes):
        panel_label(ax, "abc"[i])
    fs.family_legend(axes[0], loc="lower left", bbox_to_anchor=(0, 1.04), ncol=4, fontsize=7)
    fs.save(fig, out, "fig02_tierA_external_performance", idx, "External CRC-VAL-HE-7K performance of every model (Tier A): mean ± SD over folds × seeds (large marker) and each individual run (small dots); n = number of runs.")


def fig_cv_vs_ext(S, out, idx, A):
    ms = [m for m in S.models() if len(S.vals(m, "internal_cv", "accuracy")) and len(S.vals(m, "external_7k", "accuracy"))]
    need(ms, "need internal and external metrics")
    ms = sorted(ms, key=lambda m: S.mean(m, "external_7k", "accuracy"))
    fig, ax = plt.subplots(figsize=(fs.SINGLE + .4, 0.22 * len(ms) + .7))
    rows = []
    for i, m in enumerate(ms):
        cv, ex = S.mean(m, "internal_cv", "accuracy") * 100, S.mean(m, "external_7k", "accuracy") * 100
        ax.plot([ex, cv], [i, i], color="#bbbbbb", lw=1.2, zorder=1)
        ax.scatter(cv, i, color="white", edgecolor=fs.color(m), marker=fs.marker(m), s=28, zorder=2, lw=1)
        ax.scatter(ex, i, color=fs.color(m), marker=fs.marker(m), s=28 if fs.marker(m) != "*" else 60, zorder=3)
        ax.text(cv + .3, i, f"−{cv - ex:.1f} pp", va="center", fontsize=6, color=fs.INK2)
        rows.append(dict(model=m, cv_acc=cv, ext_acc=ex, gap_pp=cv - ex))
    ax.set_yticks(range(len(ms)), [fs.label(m) for m in ms]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Accuracy (%)   ○ internal validation (patch-level)   ● external 7K")
    pd.DataFrame(rows).to_csv(A / "domain_shift_gap.csv", index=False)
    fs.save(fig, out, "fig03_internal_vs_external_gap", idx, "Internal (patch-level validation, optimistic: no patient IDs) versus external accuracy; the gap quantifies the domain shift each model suffers.")


def fig_pareto(S, out, idx, A):
    need(len(S.cx), "results/complexity.csv missing")
    ms = [m for m in S.models() if fs.base(m) in S.cx.index]
    need(ms, "no models in complexity.csv")
    cols = [("params_M", "Parameters (M, log)"), ("gmacs", "GMACs (log)")]
    if "gpu_ms_bs1" in S.cx.columns and S.cx["gpu_ms_bs1"].notna().any():
        cols.append(("gpu_ms_bs1", "GPU latency, batch 1 (ms)"))
    fig, axes = plt.subplots(1, len(cols), figsize=(fs.DOUBLE, 2.5), sharey=True)
    rows = []
    for m in ms:
        b = fs.base(m); r = S.cx.loc[b]
        rows.append(dict(model=m, params_M=r.get("params_M"), gmacs=fs.PUBLISHED_GMACS.get(b, r.get("gmacs_fvcore")),
                         gpu_ms_bs1=r.get("gpu_ms_bs1", np.nan), ext_acc=S.mean(m, "external_7k", "accuracy") * 100,
                         ext_acc_sd=np.nan_to_num(np.std(S.vals(m, "external_7k", "accuracy") * 100, ddof=1) if len(S.vals(m, "external_7k", "accuracy")) > 1 else 0)))
    df = pd.DataFrame(rows).dropna(subset=["ext_acc"])
    for ax, (c, lab) in zip(axes, cols):
        d = df.dropna(subset=[c])
        for _, r in d.iterrows():
            ax.errorbar(r[c], r.ext_acc, yerr=r.ext_acc_sd, fmt=fs.marker(r.model), color=fs.color(r.model),
                        ms=9 if fs.marker(r.model) == "*" else 5, mec="white", mew=.5, capsize=1.5, lw=.8)
        texts = []
        for _, r in d.iterrows():
            if r.model in key_models(S, 3) or len(d) <= 8:
                texts.append(ax.text(r[c], r.ext_acc, fs.label(r.model), fontsize=5.8))
        try:   # pip install adjustText: moves labels off each other and off the markers
            from adjustText import adjust_text
            adjust_text(texts, x=list(d[c]), y=list(d.ext_acc), ax=ax, expand=(1.3, 1.6), min_arrow_len=0,
                        arrowprops=dict(arrowstyle="-", color=fs.INK2, lw=.4))
        except ImportError:
            pass
        # Pareto front (higher accuracy, lower cost)
        dd = d.sort_values(c); front, best = [], -1
        for _, r in dd.iterrows():
            if r.ext_acc > best:
                front.append(r); best = r.ext_acc
        if front:
            ax.step([r[c] for r in front], [r.ext_acc for r in front], where="post", color=fs.INK2, lw=.8, ls="--", zorder=0)
        if c != "gpu_ms_bs1":
            ax.set_xscale("log")
            from matplotlib.ticker import NullFormatter, LogLocator, ScalarFormatter
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.xaxis.set_major_formatter(ScalarFormatter()); ax.ticklabel_format(axis="x", style="plain")
        ax.set_xlabel(lab)
    axes[0].set_ylabel("External accuracy (%)")
    for i, ax in enumerate(axes):
        panel_label(ax, "abc"[i])
    fs.family_legend(axes[0], loc="lower left", bbox_to_anchor=(0, 1.08), ncol=4)
    df.to_csv(A / "pareto.csv", index=False)
    fs.save(fig, out, "fig04_accuracy_vs_cost_pareto", idx, "Accuracy–efficiency trade-off: external accuracy against parameters and GMACs" + (" and GPU latency" if len(cols) > 2 else "") + "; dashed line = Pareto front. †Mamba-teacher GMACs are the authors' published values (fvcore cannot count selective-scan kernels).")


def pooled_cm(S, m):
    ps = S.all_preds(m)
    need(ps, f"no preds for {m}")
    cm = sum(skm.confusion_matrix(y, p.argmax(1), labels=range(9)) for p, y in ps.values())
    return cm, len(ps)


def draw_cm(ax, cm, title, show_y=True):
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap=fs.SEQ_CMAP, vmin=0, vmax=1)
    for i in range(9):
        for j in range(9):
            if norm[i, j] >= .005:
                ax.text(j, i, f"{norm[i, j] * 100:.0f}", ha="center", va="center", fontsize=5.5,
                        color="white" if norm[i, j] > .55 else fs.INK)
    ax.set_xticks(range(9), CLASSES, rotation=90, fontsize=6); ax.set_yticks(range(9), CLASSES if show_y else [], fontsize=6)
    ax.grid(False); ax.set_title(title, fontsize=6.5); ax.set_xlabel("Predicted", fontsize=7)
    if show_y:
        ax.set_ylabel("True", fontsize=7)


def fig_confusion(S, out, idx, A):
    panels = [(m, fs.label(m)) for m in key_models(S, 4)]
    i8 = S.int8("student_int8")
    need(panels, "no key models")
    fig, axes = plt.subplots(1, len(panels) + (i8 is not None), figsize=(fs.DOUBLE, 2.25))
    axes = np.atleast_1d(axes)
    for k, (m, t) in enumerate(panels):
        cm, n = pooled_cm(S, m)
        draw_cm(axes[k], cm, f"{t.replace(' (', chr(10) + '(')}\nn = {n} run{'s' * (n > 1)}", k == 0)
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(A / f"confusion_{m}.csv")
    if i8 is not None:
        cm = skm.confusion_matrix(i8[1], i8[0].argmax(1), labels=range(9))
        draw_cm(axes[-1], cm, "MicroPathMamba\nINT8 (deployed)\nhost ONNX", False)
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(A / "confusion_student_int8.csv")
    shown = ", ".join(fs.label(m) for m, _ in panels) + (", and the deployed INT8 student (host ONNX)" if i8 is not None else "")
    fs.save(fig, out, "fig05_confusion_matrices", idx, f"Row-normalised confusion matrices (%) on CRC-VAL-HE-7K (external test set), pooled over runs: {shown}.")


def fig_perclass(S, out, idx, A):
    ms = S.models()
    need(ms, "no runs")
    rows = {}
    for m in ms:
        ps = S.all_preds(m)
        if ps:
            rows[fs.label(m)] = np.mean([skm.f1_score(y, p.argmax(1), average=None, labels=range(9), zero_division=0) for p, y in ps.values()], 0)
    need(rows, "no preds")
    df = pd.DataFrame(rows, index=CLASSES).T
    df = df.loc[df.mean(axis=1).sort_values().index]
    df.to_csv(A / "per_class_f1_ext.csv")
    fig, ax = plt.subplots(figsize=(fs.DOUBLE * .72, .22 * len(df) + .9))
    vmin = max(0, np.floor(df.values.min() * 10) / 10)
    im = ax.imshow(df.values, cmap=fs.SEQ_CMAP, vmin=vmin, vmax=1, aspect="auto")
    for i in range(df.shape[0]):
        for j in range(9):
            v = df.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5, color="white" if (v - vmin) / (1 - vmin) > .6 else fs.INK)
    ax.set_xticks(range(9), CLASSES); ax.set_yticks(range(len(df)), df.index); ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=.03, pad=.02, label="F1 (external)")
    fs.save(fig, out, "fig06_per_class_f1_heatmap", idx, "Per-class F1 on CRC-VAL-HE-7K (mean over runs) for every model; rows sorted by mean F1. Stroma, muscle and debris are the hardest tissue types.")


def fig_roc_pr(S, out, idx, A):
    need(S.student, "no distilled student")
    p, y = S.preds(S.student)
    fig, axes = plt.subplots(1, 3, figsize=(fs.DOUBLE, 2.4))
    cmap = plt.get_cmap("tab10")
    rows = []
    for c in range(9):
        fpr, tpr, _ = skm.roc_curve(y == c, p[:, c]); auc = skm.auc(fpr, tpr)
        pr, rc, _ = skm.precision_recall_curve(y == c, p[:, c]); ap = skm.average_precision_score(y == c, p[:, c])
        axes[0].plot(fpr, tpr, color=cmap(c), lw=1, label=f"{CLASSES[c]} {auc:.3f}")
        axes[1].plot(rc, pr, color=cmap(c), lw=1, label=f"{CLASSES[c]} {ap:.3f}")
        rows.append(dict(cls=CLASSES[c], auc=auc, ap=ap))
    axes[0].plot([0, 1], [0, 1], ls=":", color=fs.INK2, lw=.8)
    axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate", title="Student ROC (AUC)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Student precision–recall (AP)")
    axes[0].legend(fontsize=5.5, loc="lower right"); axes[1].legend(fontsize=5.5, loc="lower left")
    # macro ROC comparison, zoomed
    grid = np.linspace(0, 1, 501)
    for k, m in enumerate(key_models(S, 4)):
        pp, yy = S.preds(m)
        tprs = [np.interp(grid, *skm.roc_curve(yy == c, pp[:, c])[:2]) for c in range(9)]
        mt = np.mean(tprs, 0)
        axes[2].plot(grid, mt, color=fs.color(m), lw=1.4, ls=LSTYLES[k % len(LSTYLES)], label=f"{fs.label(m)} {skm.auc(grid, mt):.3f}")
    axes[2].set(xlim=(0, .2), ylim=(.7, 1.0), xlabel="False-positive rate", ylabel="True-positive rate", title="Macro-average ROC (zoom)")
    axes[2].legend(fontsize=5.5, loc="lower right")
    fig.subplots_adjust(wspace=.38)
    for i, ax in enumerate(axes):
        panel_label(ax, "abc"[i])
    pd.DataFrame(rows).to_csv(A / "student_roc_pr_per_class.csv", index=False)
    fs.save(fig, out, "fig07_roc_pr_curves", idx, "(a) One-vs-rest ROC and (b) precision–recall curves of the distilled student on CRC-VAL-HE-7K, per tissue class; (c) macro-average ROC of the key models (zoomed to FPR ≤ 0.2).")


def reliability(ax, p, y, title, bins=10):
    conf, ok = p.max(1), p.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1); mids = (edges[:-1] + edges[1:]) / 2
    acc = np.array([ok[(conf > lo) & (conf <= hi)].mean() if ((conf > lo) & (conf <= hi)).any() else np.nan for lo, hi in zip(edges[:-1], edges[1:])])
    cnt = np.array([((conf > lo) & (conf <= hi)).sum() for lo, hi in zip(edges[:-1], edges[1:])])
    a0 = np.nan_to_num(acc); has = cnt > 0
    ax.bar(mids[has], a0[has], 1 / bins * .92, color="#257de0", alpha=.85, label="Accuracy")
    ax.bar(mids[has], np.abs(mids - a0)[has], 1 / bins * .92, bottom=np.minimum(mids, a0)[has], color="#ec4647",
           alpha=.35, hatch="///", edgecolor="#ec4647", lw=0, label="Gap to diagonal")
    ax.plot([0, 1], [0, 1], ls="--", color=fs.INK2, lw=.8)
    ax2 = ax.inset_axes([.06, .62, .38, .3]); ax2.bar(mids, cnt / cnt.sum(), 1 / bins * .9, color=fs.INK2)
    ax2.set_xticks([]); ax2.set_yticks([]); ax2.set_title("conf. hist.", fontsize=5); ax2.grid(False)
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.set_title(title, fontsize=7); ax.text(.97, .04, f"ECE {ece(p, y) * 100:.2f}%", ha="right", fontsize=6.5, transform=ax.transAxes)


def fig_calibration(S, out, idx, A):
    ms = key_models(S, 4)
    need(ms, "no key models")
    fig, axes = plt.subplots(2, len(ms), figsize=(fs.DOUBLE, 3.6), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for k, m in enumerate(ms):
        p, y = S.preds(m)
        reliability(axes[0, k], p, y, fs.label(m))
        v = S.preds(m, kind="val")
        if v is not None:
            T = fit_temperature(*v)
            reliability(axes[1, k], temp_scale(p, T), y, f"temp.-scaled, T={T:.2f}")
        else:
            axes[1, k].axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy")
    for ax in axes[1]:
        ax.set_xlabel("Confidence")
    axes[0, 0].legend(loc="center left", fontsize=6)
    fs.save(fig, out, "fig08_reliability_diagrams", idx, "Reliability diagrams on CRC-VAL-HE-7K before (top) and after (bottom) temperature scaling fitted on the internal validation fold only; inset = confidence histogram.")
    # all models: ECE raw vs TS, and the calibration table
    rows = []
    for m in S.models():
        for run, (p, y) in S.all_preds(m).items():
            v = S.preds(m, run, "val")
            T = fit_temperature(*v) if v is not None else np.nan
            pt = temp_scale(p, T) if v is not None else p
            rows.append(dict(model=m, run=run, T=T, ece=ece(p, y), ece_ts=ece(pt, y), nll=metric_set(p, y)["nll"],
                             nll_ts=metric_set(pt, y)["nll"], brier=metric_set(p, y)["brier"], brier_ts=metric_set(pt, y)["brier"]))
    df = pd.DataFrame(rows); df.to_csv(A / "calibration_all_runs.csv", index=False)
    g = df.groupby("model").mean(numeric_only=True).loc[[m for m in S.models() if m in set(df.model)]]
    g.to_csv(A / "calibration_summary.csv")
    fig, ax = plt.subplots(figsize=(fs.SINGLE, .2 * len(g) + .8))
    yy = np.arange(len(g))
    for i, (m, r) in enumerate(g.iterrows()):
        ax.plot([r.ece_ts * 100, r.ece * 100], [i, i], color="#bbbbbb", lw=1.2, zorder=1)
        ax.scatter(r.ece * 100, i, color=fs.color(m), marker=fs.marker(m), s=24, zorder=2)
        ax.scatter(r.ece_ts * 100, i, facecolor="white", edgecolor=fs.color(m), marker=fs.marker(m), s=24, zorder=3)
    ax.set_yticks(yy, [fs.label(m) for m in g.index]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("External ECE (%)   ● raw   ○ temperature-scaled")
    fs.save(fig, out, "fig09_ece_before_after_temperature", idx, "Expected calibration error on the external set for every model, raw and after temperature scaling (temperature fitted on internal validation predictions).")
    tex = ["\\begin{tabular}{lrrrrrr}", "\\toprule", "Model & ECE (\\%) & ECE$_{TS}$ (\\%) & $T$ & NLL & NLL$_{TS}$ & Brier \\\\", "\\midrule"]
    for m, r in g.iterrows():
        tex.append(f"{fs.label(m)} & {r.ece * 100:.2f} & {r.ece_ts * 100:.2f} & {r['T']:.2f} & {r.nll:.3f} & {r.nll_ts:.3f} & {r.brier:.3f} \\\\")
    A.joinpath("_tex").mkdir(exist_ok=True)
    (A / "_tex" / "supp_calibration.tex").write_text("\n".join(tex + ["\\bottomrule", "\\end{tabular}"]) + "\n")


def fig_selective(S, out, idx, A):
    ms = key_models(S, 4)
    need(ms, "no key models")
    fig, axes = plt.subplots(1, 2, figsize=(fs.DOUBLE * .8, 2.3))
    rows = []
    for m in ms:
        p, y = S.preds(m)
        cov, acc, aurc = risk_coverage(p, y)
        axes[0].plot(cov * 100, acc * 100, color=fs.color(m), lw=1.3, label=f"{fs.label(m)} (AURC {aurc:.3f})")
        for c in (1.0, .95, .9, .8):
            rows.append(dict(model=m, coverage=c, accuracy=acc[int(c * len(y)) - 1], aurc=aurc))
    axes[0].set(xlabel="Coverage (%) — least-confident patches referred", ylabel="Accuracy on retained (%)", xlim=(50, 100))
    axes[0].invert_xaxis(); axes[0].legend(fontsize=5.5, loc="lower left")
    need(S.student, "no student")
    p, y = S.preds(S.student); conf = p.max(1); ok = p.argmax(1) == y
    bins = np.linspace(0, 1, 26)
    axes[1].hist(conf[ok], bins, color="#257de0", alpha=.8, label=f"correct (n={ok.sum():,})", density=True)
    axes[1].hist(conf[~ok], bins, color="#ec4647", alpha=.6, label=f"wrong (n={(~ok).sum():,})", density=True)
    axes[1].set(xlabel="Student max-softmax confidence", ylabel="Density"); axes[1].legend(fontsize=6, loc="upper left")
    for i, ax in enumerate(axes):
        panel_label(ax, "ab"[i])
    pd.DataFrame(rows).to_csv(A / "selective_prediction.csv", index=False)
    fs.save(fig, out, "fig10_selective_prediction", idx, "(a) Accuracy–coverage curves: accuracy on the patches kept when the least-confident ones are referred to a pathologist (AURC = area under the risk–coverage curve, lower is better). (b) Student confidence for correct versus wrong predictions.")


def fig_training(S, out, idx, A):
    ms = [m for m in key_models(S, 4) + [m for m in ABLATIONS if m in S.m] if S.history(m)]
    ms = list(dict.fromkeys(ms))
    need(ms, "no history.csv")
    fig, axes = plt.subplots(1, 3, figsize=(fs.DOUBLE, 2.7))
    for k, m in enumerate(ms):
        hs = S.history(m); L = min(len(h) for h in hs)
        ls = LSTYLES[k % len(LSTYLES)]
        for ax, col in zip(axes, ["train_loss", "val_loss", "val_acc"]):
            a = np.stack([h[col].values[:L] for h in hs]) * (100 if col == "val_acc" else 1)
            ep = np.arange(1, L + 1); mu = a.mean(0)
            c = fs.color(m) if k < 4 else plt.get_cmap("Greys")(.45 + .15 * (k - 4))
            ax.plot(ep, mu, color=c, lw=1.2, ls=ls, label=f"{fs.label(m)} (n={len(hs)})")
            if len(hs) > 1:
                ax.fill_between(ep, a.min(0), a.max(0), color=c, alpha=.15, lw=0)
    for ax, t in zip(axes, ["Training loss", "Validation loss (internal)", "Validation accuracy (%)"]):
        ax.set(xlabel="Epoch", title=t)
    h, l = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(wspace=.3, bottom=.33)
    fig.legend(h, l, fontsize=6, loc="upper center", bbox_to_anchor=(.5, 0.12), ncol=min(3, len(l)))
    for i, ax in enumerate(axes):
        panel_label(ax, "abc"[i])
    fs.save(fig, out, "fig11_training_curves", idx, "Training dynamics (mean over runs; band = min–max across folds/seeds). The best checkpoint is selected on internal validation loss with early stopping. The distilled student's training loss includes the distillation term, so its scale differs from the cross-entropy-only runs.")


def fig_ablation(S, out, idx, A):
    ms = [m for m in ABLATIONS if m in S.m] + ([S.student] if S.student else [])
    need(len(ms) >= 2, "need at least two student variants")
    keys = [("accuracy", "Accuracy (%)", 100), ("balanced_accuracy", "Balanced acc. (%)", 100),
            ("f1_macro", "Macro-F1 (×100)", 100), ("mcc", "MCC (×100)", 100)]
    fig, ax = plt.subplots(figsize=(fs.DOUBLE * .7, 2.4))
    w = .8 / len(ms); rows = []
    shades = ["#b3d1f5", "#7fb1ec", "#4b92e5", "#2d6fc0", "#257de0"]
    for j, m in enumerate(ms):
        for i, (k, _, s) in enumerate(keys):
            v = S.vals(m, "external_7k", k) * s
            x = i + (j - (len(ms) - 1) / 2) * w
            col = "#257de0" if m == S.student else shades[j % 4]
            ax.bar(x, v.mean(), w * .9, color=col, edgecolor="white", lw=.5, label=fs.label(m) if i == 0 else None)
            if len(v) > 1:
                ax.errorbar(x, v.mean(), v.std(ddof=1), color=fs.INK, capsize=1.5, lw=.7)
            ax.scatter(np.full(len(v), x), v, s=3, color=fs.INK, zorder=3)
            rows.append(dict(model=m, metric=k, mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan, n=len(v)))
    lo = min(r["mean"] for r in rows) - 8
    ax.set_ylim(max(0, lo), 100); ax.set_xticks(range(len(keys)), [k[1] for k in keys]); ax.grid(axis="x", visible=False)
    ax.legend(fontsize=6, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.22))
    pd.DataFrame(rows).to_csv(A / "ablation.csv", index=False)
    fs.save(fig, out, "fig12_ablation_student", idx, "Ablation of the student on CRC-VAL-HE-7K: from-scratch backbone, no SSM blocks (CNN only), SSM without distillation, and SSM with distillation from the best Mamba teacher (mean ± SD; dots = runs).")


def stats_vs_student(S, A):
    need(S.student, "no student")
    ref_runs = S.all_preds(S.student)
    rp, y = S.preds(S.student)
    rows = []
    for m in S.models():
        if m == S.student or S.preds(m) is None:
            continue
        p, y2 = S.preds(m)
        if len(y2) != len(y) or (y2 != y).any():
            continue
        a_ok, b_ok = rp.argmax(1) == y, p.argmax(1) == y
        b, c, pv = mcnemar(a_ok, b_ok)
        d = b_ok.astype(float) - a_ok.astype(float)
        lo, hi = boot_ci(lambda i: d[i].mean(), len(y))
        f1d = lambda i: skm.f1_score(y[i], p[i].argmax(1), average="macro") - skm.f1_score(y[i], rp[i].argmax(1), average="macro")  # noqa: E731
        f_lo, f_hi = boot_ci(f1d, len(y), 500)
        # across matched runs
        common = sorted(set(ref_runs) & set(S.all_preds(m)))
        da = [(S.preds(m, r)[0].argmax(1) == y).mean() - (S.preds(S.student, r)[0].argmax(1) == y).mean() for r in common]
        wil = sst.wilcoxon(da).pvalue if len(da) >= 3 and np.any(np.array(da) != 0) else np.nan
        rows.append(dict(model=m, delta_acc_pp=d.mean() * 100, ci_lo_pp=lo * 100, ci_hi_pp=hi * 100,
                         delta_f1=f1d(np.arange(len(y))), f1_ci_lo=f_lo, f1_ci_hi=f_hi,
                         student_right_other_wrong=b, student_wrong_other_right=c, mcnemar_p=pv,
                         matched_runs=len(common), mean_run_delta_pp=np.mean(da) * 100 if da else np.nan, wilcoxon_p=wil))
    df = pd.DataFrame(rows)
    if len(df):
        df["mcnemar_p_holm"] = holm(df.mcnemar_p.values)
    df.to_csv(A / "stats_vs_student.csv", index=False)
    return df


def fig_forest(S, out, idx, A):
    df = stats_vs_student(S, A)
    need(len(df), "no comparable models")
    df = df.sort_values("delta_acc_pp")
    fig, ax = plt.subplots(figsize=(fs.SINGLE + .6, .22 * len(df) + .9))
    for i, r in enumerate(df.itertuples()):
        ax.errorbar(r.delta_acc_pp, i, xerr=[[r.delta_acc_pp - r.ci_lo_pp], [r.ci_hi_pp - r.delta_acc_pp]], fmt=fs.marker(r.model),
                    color=fs.color(r.model), capsize=2, lw=1, ms=5)
        star = "***" if r.mcnemar_p_holm < .001 else "**" if r.mcnemar_p_holm < .01 else "*" if r.mcnemar_p_holm < .05 else "n.s."
        ax.text(1.01, i, star, transform=ax.get_yaxis_transform(), va="center", fontsize=6.5)
    ax.axvline(0, color=fs.INK, lw=.8)
    ax.set_yticks(range(len(df)), [fs.label(m) for m in df.model]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Δ external accuracy vs. distilled student (pp)\n(paired bootstrap 95% CI; Holm-adjusted McNemar)")
    fs.save(fig, out, "fig13_paired_differences_forest", idx, "Paired accuracy difference of every model relative to the distilled student on the same 7,180 external patches (fold-0/seed-1 models), with 95% paired-bootstrap CI and Holm-corrected exact McNemar significance (* p<.05, ** p<.01, *** p<.001).")


def fig_mcnemar_matrix(S, out, idx, A):
    ms = [m for m in S.models() if S.preds(m) is not None]
    need(len(ms) >= 3, "need ≥3 models")
    y = S.preds(ms[0])[1]
    ms = [m for m in ms if len(S.preds(m)[1]) == len(y)]
    ok = {m: S.preds(m)[0].argmax(1) == y for m in ms}
    pairs = list(combinations(range(len(ms)), 2))
    raw = [mcnemar(ok[ms[i]], ok[ms[j]])[2] for i, j in pairs]
    adj = holm(raw)
    M = np.full((len(ms), len(ms)), np.nan)
    for (i, j), p in zip(pairs, adj):
        M[i, j] = M[j, i] = p
    pd.DataFrame(M, index=ms, columns=ms).to_csv(A / "pairwise_mcnemar_holm.csv")
    fig, ax = plt.subplots(figsize=(fs.DOUBLE * .75, fs.DOUBLE * .65))
    L = -np.log10(np.clip(M, 1e-300, 1))
    im = ax.imshow(np.minimum(L, 10), cmap="Purples", vmin=0, vmax=10)
    for i in range(len(ms)):
        for j in range(len(ms)):
            if i != j:
                ax.text(j, i, "•" if M[i, j] < .05 else "", ha="center", va="center", fontsize=6, color="white" if L[i, j] > 5 else fs.INK)
    lab = [fs.label(m) for m in ms]
    ax.set_xticks(range(len(ms)), lab, rotation=90, fontsize=6); ax.set_yticks(range(len(ms)), lab, fontsize=6); ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=.04, pad=.02, label="−log10 Holm-adjusted p (capped at 10); • = p < 0.05")
    fs.save(fig, out, "fig14_pairwise_mcnemar", idx, "All pairwise exact McNemar tests between models on CRC-VAL-HE-7K (fold-0/seed-1), Holm–Bonferroni corrected over all pairs.")


def fig_cd(S, out, idx, A):
    ms = [m for m in S.models() if len(S.m[m]) > 0]
    runs = set.intersection(*[set(S.m[m]) for m in ms]) if ms else set()
    # keep the largest set of models sharing ≥3 runs
    if len(runs) < 3:
        cnt = pd.Series([r for m in ms for r in S.m[m]]).value_counts()
        runs = set(cnt[cnt == cnt.max()].index)
        ms = [m for m in ms if runs <= set(S.m[m])]
    need(len(runs) >= 3 and len(ms) >= 3, "need ≥3 models sharing ≥3 runs")
    runs = sorted(runs)
    X = np.array([[S.m[m][r]["json"]["external_7k"]["accuracy"] for m in ms] for r in runs])
    fr = sst.friedmanchisquare(*X.T)
    ranks = np.mean([sst.rankdata(-x) for x in X], 0)
    k, N = len(ms), len(runs)
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268,
         13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544}.get(k, 3.6)
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    json.dump(dict(models=ms, runs=runs, friedman_chi2=fr.statistic, friedman_p=fr.pvalue, mean_ranks=dict(zip(ms, ranks)),
                   nemenyi_cd=cd), open(A / "friedman_nemenyi.json", "w"), indent=1, default=float)
    o = np.argsort(ranks)
    fig, ax = plt.subplots(figsize=(fs.DOUBLE, .16 * k + 1.0))
    ax.set_xlim(.5, k + .5); ax.axis("off")
    ax.hlines(0, 1, k, color=fs.INK, lw=.8)
    for t in range(1, k + 1):
        ax.vlines(t, 0, .12, color=fs.INK, lw=.6); ax.text(t, .2, str(t), ha="center", fontsize=6.5)
    ax.plot([1, min(1 + cd, k)], [.8, .8], color=fs.INK, lw=1.2); ax.text(1 + min(cd, k - 1) / 2, .9, f"CD = {cd:.2f}" + (" (wider than the rank range: too few runs)" if cd > k - 1 else ""), ha="center", fontsize=6.5)
    lines = []
    for a in range(k):
        b = max(j for j in range(a, k) if ranks[o[j]] - ranks[o[a]] <= cd)
        if b > a and not any(a >= l0 and b <= l1 for l0, l1 in lines):
            lines.append((a, b))
    for n, (a, b) in enumerate(lines):
        ax.plot([ranks[o[a]] - .05, ranks[o[b]] + .05], [-.15 - .12 * n] * 2, color=fs.INK, lw=2.2, solid_capstyle="butt")
    top = -.35 - .12 * len(lines)
    half = (k + 1) // 2
    for n, i in enumerate(o):
        left = n < half; yy = top - (n if left else k - 1 - n) * .5
        xe = .6 if left else k + .4
        ax.plot([ranks[i], ranks[i], xe], [0, yy, yy], color=fs.color(ms[i]), lw=.8)
        ax.text(xe + (-.05 if left else .05), yy, f"{fs.label(ms[i])} ({ranks[i]:.1f})", ha="right" if left else "left", va="center", fontsize=6)
    ax.set_ylim(top - half * .5, 1.2)
    ax.set_title(f"Mean rank by external accuracy over {N} matched runs — Friedman χ²={fr.statistic:.1f}, p={fr.pvalue:.2g}", fontsize=7.5)
    fs.save(fig, out, "fig15_critical_difference", idx, "Critical-difference diagram (Friedman test + Nemenyi post-hoc, α=0.05) over the matched fold×seed runs; models joined by a bar are not significantly different.")


def fig_confusion_pairs(S, out, idx, A):
    ms = key_models(S, 2)
    need(ms, "no key models")
    fig, ax = plt.subplots(figsize=(fs.SINGLE + .5, 2.6))
    rows = []
    for m in ms:
        cm, _ = pooled_cm(S, m)
        n = cm / cm.sum(1, keepdims=True)
        for i in range(9):
            for j in range(9):
                if i != j:
                    rows.append(dict(model=m, true=CLASSES[i], pred=CLASSES[j], rate=n[i, j]))
    df = pd.DataFrame(rows)
    top = df[df.model == ms[0]].nlargest(10, "rate")[["true", "pred"]].apply(tuple, axis=1).tolist()
    w = .8 / len(ms)
    for k, m in enumerate(ms):
        d = df[df.model == m].set_index(["true", "pred"]).loc[top]
        ax.barh(np.arange(10) + (k - (len(ms) - 1) / 2) * w, d.rate * 100, w * .9, color=fs.color(m), label=fs.label(m))
    ax.set_yticks(range(10), [f"{t} → {p}" for t, p in top]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of true-class patches misclassified (%)"); ax.legend(fontsize=6, loc="lower right")
    df.to_csv(A / "confusion_pairs.csv", index=False)
    fs.save(fig, out, "fig16_top_confusions", idx, "The ten most frequent student errors (true → predicted) on CRC-VAL-HE-7K, compared with the teacher; most are morphologically adjacent tissues (stroma/muscle, debris/lymphocytes, normal/tumour).")


DEPLOYED = [("micropathmamba_int8", "student_int8", None), ("micropathmamba_decayfp", "student_int8_decayfp", None),
            ("micropathmamba_cnn", "micropathmamba_cnn_int8", "micropathmamba_cnn")] + [(m, f"{m}_int8", m) for m in LIGHT]


def int8_rows(S):
    rows = []
    for key, folder, fpm in DEPLOYED:
        i8 = S.int8(folder)
        fpm = fpm or S.student
        f32 = S.preds(fpm) if fpm else None
        if i8 is None or f32 is None or len(i8[1]) != len(f32[1]):
            continue
        a, b = metric_set(f32[0], f32[1]), metric_set(*i8)
        rows.append(dict(model=key, fp32_model=fpm, **{f"fp32_{k}": v for k, v in a.items()}, **{f"int8_{k}": v for k, v in b.items()},
                         agreement=float((f32[0].argmax(1) == i8[0].argmax(1)).mean()),
                         mcnemar_p=mcnemar(f32[0].argmax(1) == f32[1], i8[0].argmax(1) == i8[1])[2],
                         mean_abs_prob_diff=float(np.abs(f32[0] - i8[0]).max(1).mean())))
    return pd.DataFrame(rows)


def int8_deltas(S, df):
    """INT8 - FP32 accuracy (pp) per model for the uniform and the best-practical recipe. Read from
    results/tierC_int8_host.json (a copy of stm32/tierC_int8_host_*.json: both sides evaluated in ONNX Runtime on the
    final checkpoints) and results/best_practical/<model>_metrics.json; falls back to the prediction files."""
    f = S.res / "tierC_int8_host.json"
    if not f.exists():
        d = df.assign(uniform=(df.int8_accuracy - df.fp32_accuracy) * 100)
        d = d.assign(best=np.nan, model=d.model.replace({"micropathmamba_int8": S.student, "micropathmamba_decayfp": S.student}))
        return d.drop_duplicates("model").sort_values("uniform")
    rows = []
    for k, v in json.loads(f.read_text())["models"].items():
        if k.endswith("all_int8_decay"):
            continue
        name = {"student_kd": S.student or "micropathmamba_kd-mambavision_t", "student_nokd": "micropathmamba"}.get(k, k)
        bp = S.res / "best_practical" / f"{k}_metrics.json"
        best = (json.loads(bp.read_text())["accuracy"] - v["fp32"]["accuracy"]) * 100 if bp.exists() else v["delta_acc_pp"]
        rows.append(dict(model=name, uniform=v["delta_acc_pp"], best=best))
    return pd.DataFrame(rows).sort_values("uniform")


def fig_int8(S, out, idx, A):
    df = int8_rows(S)
    need(len(df), "no INT8 predictions (results/*_int8/preds.npz)")
    df.to_csv(A / "int8_vs_fp32.csv", index=False)
    i8 = S.int8("student_int8"); f32 = S.preds(S.student) if S.student else None
    fig, axes = plt.subplots(1, 3, figsize=(fs.DOUBLE, 2.5), gridspec_kw=dict(width_ratios=[1.2, 1, 1]), layout="constrained")
    if i8 is not None and f32 is not None:
        y = i8[1]
        a32 = [(f32[0].argmax(1)[y == c] == c).mean() * 100 for c in range(9)]
        a8 = [(i8[0].argmax(1)[y == c] == c).mean() * 100 for c in range(9)]
        x = np.arange(9)
        axes[0].bar(x - .2, a32, .38, color="#257de0", label="FP32 (PyTorch)")
        axes[0].bar(x + .2, a8, .38, color="#f47230", label="INT8 (ONNX QDQ)")
        axes[0].set_xticks(x, CLASSES, rotation=45); axes[0].set_ylabel("Per-class recall (%)")
        axes[0].set_ylim(max(0, min(a32 + a8) - 10), 100); axes[0].legend(fontsize=6, loc="upper center", bbox_to_anchor=(.5, -.22), ncol=2, columnspacing=.8, handlelength=1.2); axes[0].grid(axis="x", visible=False)
        axes[0].set_title("Student, per class")
        axes[2].scatter(f32[0].max(1), i8[0].max(1), s=1, alpha=.15, color="#257de0", rasterized=True)
        axes[2].plot([0, 1], [0, 1], ls="--", color=fs.INK2, lw=.8)
        axes[2].set(xlabel="FP32 confidence", ylabel="INT8 confidence", title=f"Agreement {(f32[0].argmax(1) == i8[0].argmax(1)).mean() * 100:.2f}%")
    else:
        axes[0].axis("off"); axes[2].axis("off")
    lab = {"micropathmamba_int8": "MicroPathMamba", "micropathmamba_decayfp": "MicroPathMamba (decay FP)"}
    d = int8_deltas(S, df)
    axes[1].barh(range(len(d)), d.uniform, color=[fs.color(k) for k in d.model], alpha=.55, height=.62, label="Uniform MinMax")
    axes[1].scatter(d.best, range(len(d)), marker="|", s=45, color=fs.INK, lw=1.6, zorder=4, label="Best-practical")
    for i, v in enumerate(d.uniform):
        axes[1].text(np.nanmin([v, d.best.iloc[i], 0]) - 3, i, f"{v:+.2f}".replace("-", "−"), va="center", ha="right", fontsize=5.4, color=fs.INK2)
    axes[1].set_xlim(-124, 4)
    axes[1].legend(fontsize=6, loc="upper center", bbox_to_anchor=(.3, -.22), ncol=2, columnspacing=.8, handlelength=1.2)
    axes[1].set_yticks(range(len(d)), [fs.label(k) for k in d.model], fontsize=6)
    axes[1].axvline(0, color=fs.INK, lw=.8); axes[1].set_xlabel("INT8 − FP32 accuracy (pp)"); axes[1].grid(axis="y", visible=False)
    axes[1].set_title("Quantisation drop")
    for i, ax in enumerate(axes):
        panel_label(ax, "abc"[i])
    fs.save(fig, out, "fig17_int8_quantisation", idx, "Post-training INT8 quantisation (QDQ, per-channel, 512 calibration patches): (a) per-class recall of the student before/after, (b) accuracy change of every deployed model with the uniform MinMax recipe (bars, values) and with the best-practical calibration (black ticks), (c) FP32 vs INT8 top-1 confidence of the student per patch.")
    tex = ["\\begin{tabular}{lcccccc}", "\\toprule", "Model & FP32 Acc & INT8 Acc & $\\Delta$ (pp) & INT8 F1 & INT8 MCC & Agree (\\%) \\\\", "\\midrule"]
    for r in df.itertuples():
        tex.append(f"{lab.get(r.model, fs.label(r.model))} & {r.fp32_accuracy * 100:.2f} & {r.int8_accuracy * 100:.2f} & "
                   f"{(r.int8_accuracy - r.fp32_accuracy) * 100:+.2f} & {r.int8_f1_macro:.3f} & {r.int8_mcc:.3f} & {r.agreement * 100:.2f} \\\\")
    (A / "_tex").mkdir(exist_ok=True)
    (A / "_tex" / "supp_int8.tex").write_text("\n".join(tex + ["\\bottomrule", "\\end{tabular}"]) + "\n")


ST_LABEL = {"micropathmamba": "MicroPathMamba", "micropathmamba_int8": "MicroPathMamba", "micropathmamba_decayfp": "MicroPathMamba (decay FP)"}


TIERB_ORDER = ["micropathmamba", "micropathmamba_cnn", "mobilenetv3_s", "mobilenetv4_s", "mobileone_s0",
               "efficientnet_lite0", "repvit_m0_9", "fastvit_t8", "mobilenetv4_m", "vmamba_t", "mambavision_t"]


def fig_stm32_memory(S, out, idx, A):
    """Tier B: where each INT8 model lives on the STM32N6 and how much of it runs on the NPU.
    Reads results/stm32_measurements.json["deployability"] (scripts/import_tierb.py fills it from ST Edge AI analyze).
    A failed analysis is drawn as a row with its reason, because it is a result."""
    dep = S.st.get("deployability", {})
    dep = {k: v for k, v in dep.items() if v.get("weights_mb") is not None or str(v.get("status")).upper() == "FAIL"}
    need(dep, "no deployability numbers in results/stm32_measurements.json (run scripts/import_tierb.py)")
    dep = {k: {**v, "status": str(v.get("status") or "OK").upper()} for k, v in dep.items()}
    need(any(v.get("epochs_total") for v in dep.values()), "no epoch counts: run scripts/import_tierb.py on stm32/tierB_analyze/*.csv first")
    ks = [k for k in TIERB_ORDER if k in dep] + [k for k in dep if k not in TIERB_ORDER]
    ks = ks[::-1]                                   # first in the list = top row
    n = len(ks); y = np.arange(n)
    fig, axes = plt.subplots(1, 2, figsize=(fs.DOUBLE, .27 * n + 1.25), sharey=True, gridspec_kw=dict(width_ratios=[1.55, 1]))
    ax = axes[0]
    C_INT, C_EXTA, C_W = "#257de0", "#ec4647", "#9cc9a8"
    cap = 12.0
    for i, k in enumerate(ks):
        d = dep[k]
        if d.get("status") == "FAIL":
            txt = "Failed. INT8: " + (d.get("failure") or "see log")
            if d.get("note_fp32"):
                txt += "\nFP32: " + d["note_fp32"].replace("FP32 analyse: ", "")
            ax.text(0.1, i, txt, va="center", fontsize=5.5, color="#ec4647", style="italic", linespacing=1.1)
            continue
        ia = d.get("internal_activations_mb"); ea = d.get("external_activations_mb") or 0.0
        if ia is None:
            ia = (d.get("activations_mb") or 0) - ea
        w = d["weights_mb"]
        ax.barh(i, ia, color=C_INT, height=.62)
        ax.barh(i, ea, left=ia, color=C_EXTA, height=.62)
        ax.barh(i, min(w, cap - ia - ea), left=ia + ea, color=C_W, height=.62)
        tot = ia + ea + w
        lab = f"{tot:.1f} MB" + ("  (activations spill to external PSRAM)" if ea > 0 else "")
        if tot > cap:
            lab = f"→ {tot:.1f} MB" + ("  (spills to PSRAM)" if ea > 0 else "")
        ax.text(min(tot, cap) + .12, i, lab, va="center", fontsize=5.6, color=fs.INK2)
    pool = S.st.get("npu_internal_act_mb")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C_INT, label="Activations, on-chip RAM"), Patch(color=C_EXTA, label="Activations, external PSRAM"),
                       Patch(color=C_W, label="Weights, external flash (XIP)")], fontsize=6, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_xlim(0, cap * 1.32); ax.set_xlabel("INT8 memory footprint (MB)"); ax.set_ylim(-.6, n - .4)
    ax.set_yticks(y, [("✗ " if dep[k].get("status") == "FAIL" else "") + ST_LABEL.get(k, fs.label(k)) for k in ks])
    for t, k in zip(ax.get_yticklabels(), ks):
        if k.startswith("micropathmamba") and k != "micropathmamba_cnn":
            t.set_fontweight("bold")
        if dep[k].get("status") == "FAIL":
            t.set_color("#ec4647")
    ax.grid(axis="y", visible=False)
    ax2 = axes[1]
    for i, k in enumerate(ks):
        d = dep[k]
        if d.get("status") == "FAIL" or not d.get("epochs_total"):
            continue
        tot = d["epochs_total"]; hw = 100 * (d.get("epochs_hw") or 0) / tot
        hy = 100 * (d.get("epochs_hybrid") or 0) / tot; sw = 100 - hw - hy
        ax2.barh(i, hw, color="#6a4ce2", height=.62)
        ax2.barh(i, hy, left=hw, color="#c3b5f5", height=.62)
        ax2.barh(i, sw, left=hw + hy, color="#d9d9d9", height=.62)
        ax2.text(1.5, i, f"{hw:.0f}%", va="center", fontsize=5.6, color="white", fontweight="bold")
        fb = d.get("fallback_ops")
        if fb and fb != "none":
            ax2.text(101.5, i, fb, va="center", fontsize=5, color=fs.INK2, clip_on=False)
    ax2.legend(handles=[Patch(color="#6a4ce2", label="NPU (HW)"), Patch(color="#c3b5f5", label="Hybrid"),
                        Patch(color="#d9d9d9", label="CPU (SW)")], fontsize=6, loc="lower left", bbox_to_anchor=(0.05, 1.0), ncol=3, columnspacing=.8)
    ax2.set_xlim(0, 100); ax2.set_xlabel("Neural-ART epochs (%)"); ax2.grid(axis="y", visible=False)
    for i, a_ in enumerate(axes):
        panel_label(a_, "ab"[i])
    rows = {k: {kk: vv for kk, vv in dep[k].items() if kk != "memory_map"} for k in ks[::-1]}
    pd.DataFrame(rows).T.to_csv(A / "stm32_deployability.csv")
    v = S.st.get("st_edge_ai_version") or "XX"; board = S.st.get("board") or "STM32N6"
    fs.save(fig, out, "fig18_stm32_memory_and_npu_mapping", idx,
            f"Tier B deployability on the {board} (ST Edge AI Core {v}, INT8, default N6 memory pool). "
            "(a) Memory placement reported by the analyser: activations in on-chip RAM, activations that spill to external PSRAM, "
            "and weights executed in place from external flash. (b) Share of Neural-ART epochs mapped to the NPU, hybrid, or CPU software, "
            "with the most frequent fallback operators (Quantize/Dequantize omitted). Failed analyses are reported as results.")


def fig_stm32_ondevice(S, out, idx, A):
    dev = {k: v for k, v in S.st.get("on_device", {}).items() if v.get("latency_ms") is not None}
    need(dev, "no on-board latency in results/stm32_measurements.json")
    ks = sorted(dev, key=lambda k: dev[k]["latency_ms"])
    fig, axes = plt.subplots(1, 3, figsize=(fs.DOUBLE, 2.4), gridspec_kw=dict(width_ratios=[1.1, 1, 1.3]))
    y = np.arange(len(ks)); lab = [ST_LABEL.get(k, fs.label(k)) for k in ks]
    col = ["#257de0" if k.startswith("micropathmamba_") and k != "micropathmamba_cnn" else fs.color(k) for k in ks]
    axes[0].barh(y, [dev[k]["latency_ms"] for k in ks], xerr=[dev[k].get("latency_sd_ms") or 0 for k in ks], color=col, capsize=1.5)
    axes[0].set_yticks(y, lab, fontsize=6); axes[0].set_xlabel("On-board latency (ms)"); axes[0].grid(axis="y", visible=False)
    e = [dev[k].get("energy_mj") or 0 for k in ks]
    axes[1].barh(y, e, color=col); axes[1].set_yticks(y, []); axes[1].set_xlabel("Energy / inference (mJ)"); axes[1].grid(axis="y", visible=False)
    for k in ks:
        acc = dev[k].get("int8_acc")
        if acc is None:
            continue
        axes[2].scatter(dev[k]["latency_ms"], acc * 100, color="#257de0" if k.startswith("micropathmamba_") and k != "micropathmamba_cnn" else fs.color(k),
                        marker="*" if k.startswith("micropathmamba") else fs.marker(k), s=60 if k.startswith("micropathmamba") else 25)
        axes[2].annotate(ST_LABEL.get(k, fs.label(k)), (dev[k]["latency_ms"], acc * 100), xytext=(3, 2), textcoords="offset points", fontsize=5.5)
    axes[2].set(xlabel="On-board latency (ms)", ylabel="INT8 external accuracy (%)")
    for i, ax in enumerate(axes):
        panel_label(ax, "abc"[i])
    pd.DataFrame(dev).T.to_csv(A / "stm32_on_device.csv")
    v = S.st.get("st_edge_ai_version") or "XX"; mhz = S.st.get("npu_mhz") or "XX"
    fs.save(fig, out, "fig19_stm32_latency_energy", idx, f"Tier C on-board results on the STM32N6570-DK (ST Edge AI Core {v}; CPU 800 MHz, NPU {mhz} MHz): (a) latency (mean ± SD), (b) energy per inference, (c) accuracy–latency trade-off of the INT8 models.")


# ============================================================ tables
def pm(v, k=100, d=2):
    v = np.asarray(v, float) * k
    return "--" if not len(v) else (f"{v.mean():.{d}f}" if len(v) == 1 else f"{v.mean():.{d}f}$\\pm${v.std(ddof=1):.{d}f}")


def tables(S, out, idx, A):
    T = A / "_tex"; T.mkdir(exist_ok=True)
    # full metric table (all models, all runs, recomputed from predictions so Brier/NLL are included)
    rows = []
    for m in S.models():
        for run, (p, y) in S.all_preds(m).items():
            rows.append(dict(model=m, run=run, **metric_set(p, y)))
    need(rows, "no predictions")
    df = pd.DataFrame(rows); df.to_csv(A / "all_metrics_all_runs.csv", index=False)
    g = df.groupby("model")
    summ = pd.concat([g.mean(numeric_only=True), g.std(numeric_only=True).add_suffix("_sd"), g.size().rename("n")], axis=1)
    summ.loc[[m for m in S.models() if m in summ.index]].to_csv(A / "all_metrics_summary.csv")
    keys = [("accuracy", 100, 2), ("balanced_accuracy", 100, 2), ("f1_macro", 1, 3), ("mcc", 1, 3), ("kappa", 1, 3),
            ("auc_macro", 1, 4), ("ece", 100, 2), ("brier", 1, 3), ("nll", 1, 3)]
    tex = ["\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l" + "c" * len(keys) + "r}", "\\toprule",
           "Model & Acc (\\%) & Bal. Acc (\\%) & Macro-F1 & MCC & $\\kappa$ & AUC & ECE (\\%) & Brier & NLL & $n$ \\\\", "\\midrule"]
    for m in S.models():
        d = df[df.model == m]
        if len(d):
            tex.append(fs.label(m) + " & " + " & ".join(pm(d[k], s, dd) for k, s, dd in keys) + f" & {len(d)} \\\\")
    (T / "supp_full_metrics.tex").write_text("\n".join(tex + ["\\bottomrule", "\\end{tabular}}"]) + "\n")

    # per-class table for the student, with bootstrap CIs
    if S.student:
        p, y = S.preds(S.student); pr = p.argmax(1); rows = []
        for c in range(9):
            t, q = y == c, pr == c
            sens = lambda i: (q[i] & t[i]).sum() / max(t[i].sum(), 1)  # noqa: E731
            spec = lambda i: (~q[i] & ~t[i]).sum() / max((~t[i]).sum(), 1)  # noqa: E731
            prec = lambda i: (q[i] & t[i]).sum() / max(q[i].sum(), 1)  # noqa: E731
            f1 = lambda i: skm.f1_score(t[i], q[i], zero_division=0)  # noqa: E731
            al = np.arange(len(y)); r = dict(cls=CLASSES[c], n=int(t.sum()))
            for nm, fn in [("precision", prec), ("recall", sens), ("specificity", spec), ("f1", f1)]:
                lo, hi = boot_ci(fn, len(y), 500); r.update({nm: fn(al), f"{nm}_lo": lo, f"{nm}_hi": hi})
            r["auc"] = skm.roc_auc_score(t, p[:, c]); rows.append(r)
        pc = pd.DataFrame(rows); pc.to_csv(A / "student_per_class_ci.csv", index=False)
        tex = ["\\begin{tabular}{lrccccc}", "\\toprule", "Class & $n$ & Precision & Recall & Specificity & F1 & AUC \\\\", "\\midrule"]
        f = lambda r, k: f"{r[k] * 100:.1f} [{r[k + '_lo'] * 100:.1f}, {r[k + '_hi'] * 100:.1f}]"  # noqa: E731
        for _, r in pc.iterrows():
            tex.append(f"{fs.CLASS_LONG[r.cls]} ({r.cls}) & {r.n} & {f(r, 'precision')} & {f(r, 'recall')} & {f(r, 'specificity')} & {f(r, 'f1')} & {r.auc:.4f} \\\\")
        (T / "supp_student_per_class.tex").write_text("\n".join(tex + ["\\bottomrule", "\\end{tabular}"]) + "\n")
    # statistics table
    sp = A / "stats_vs_student.csv"
    if sp.exists():
        st = pd.read_csv(sp)
        tex = ["\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{lcccccc}", "\\toprule",
               "Model & $\\Delta$Acc (pp) [95\\% CI] & $\\Delta$F1 [95\\% CI] & $b$/$c$ & McNemar $p$ & Holm $p$ & Wilcoxon $p$ (runs) \\\\", "\\midrule"]
        for r in st.itertuples():
            tex.append(f"{fs.label(r.model)} & {r.delta_acc_pp:+.2f} [{r.ci_lo_pp:+.2f}, {r.ci_hi_pp:+.2f}] & {r.delta_f1:+.3f} [{r.f1_ci_lo:+.3f}, {r.f1_ci_hi:+.3f}] & "
                       f"{r.student_right_other_wrong}/{r.student_wrong_other_right} & {r.mcnemar_p:.2g} & {r.mcnemar_p_holm:.2g} & "
                       + ("--" if np.isnan(r.wilcoxon_p) else f"{r.wilcoxon_p:.2g} ({r.matched_runs})") + " \\\\")
        (T / "supp_stats_vs_student.tex").write_text("\n".join(tex + ["\\bottomrule", "\\end{tabular}}"]) + "\n")


# ============================================================ main
FIGS = [fig_dataset, fig_tierA, fig_cv_vs_ext, fig_pareto, fig_confusion, fig_perclass, fig_roc_pr, fig_calibration,
        fig_selective, fig_training, fig_ablation, fig_forest, fig_mcnemar_matrix, fig_cd, fig_confusion_pairs,
        fig_int8, fig_stm32_memory, fig_stm32_ondevice, tables]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None, help="figures folder (default paper/figures, or figures_demo with --demo)")
    ap.add_argument("--tables", default="paper/tables")
    ap.add_argument("--demo", action="store_true", help="use runs_demo/results_demo and stamp SYNTHETIC on every figure")
    ap.add_argument("--only", nargs="*", help="run only these functions, e.g. fig_int8 tables")
    ap.add_argument("--final", action="store_true",
                    help="no PRELIMINARY note; by default it is added while any model has fewer than --min-runs runs")
    ap.add_argument("--min-runs", type=int, default=3, help="runs per model (folds x seeds) needed to call results final")
    a = ap.parse_args()
    if a.demo:
        a.runs, a.results, fs.WATERMARK = "runs_demo", "results_demo", "SYNTHETIC DEMO – NOT RESULTS"
        a.out = a.out or "figures_demo"; a.tables = str(Path(a.out) / "tables")
    out = Path(a.out or "paper/figures"); A = Path(a.results) / "analysis" if not a.demo else out / "analysis"
    A.mkdir(parents=True, exist_ok=True)
    fs.setup()
    S = Store(Path(a.runs), Path(a.results))
    print(f"models: {len(S.m)} | runs: {sum(len(v) for v in S.m.values())} | student: {S.student} | best teacher: {S.teacher}")
    nruns = [len(v) for v in S.m.values()]
    if not a.demo and not a.final and nruns and min(nruns) < a.min_runs:
        runs = sorted({r for v in S.m.values() for r in v})
        fs.BANNER = (f"PRELIMINARY: {len(S.m)} models, " + ("run " + runs[0].replace("_", " ") if len(runs) == 1 else f"{len(runs)} fold/seed runs")
                     + " — not final")
        print("  ", fs.BANNER)
    idx, skipped = [], []
    for f in FIGS:
        if a.only and f.__name__ not in a.only:
            continue
        try:
            f(S, out, idx, A)
        except SkipFig as e:
            skipped.append((f.__name__, str(e))); print(f"  skip {f.__name__}: {e}")
        except Exception as e:  # noqa: BLE001  one broken figure must not stop the rest
            skipped.append((f.__name__, f"ERROR {type(e).__name__}: {e}")); traceback.print_exc()
    tdir = Path(a.tables); tdir.mkdir(parents=True, exist_ok=True)
    for t in (A / "_tex").glob("*.tex"):
        (tdir / t.name).write_text(t.read_text())
    if a.only:
        print(f"{len(idx)} figures -> {out}/ (FIGURES.md not rewritten with --only)")
        return
    md = ["# Figures (auto-generated by scripts/make_figures.py)", ""]
    if fs.WATERMARK:
        md += ["**SYNTHETIC DEMO DATA. These figures show the layout only. They are not results.**", ""]
    if fs.BANNER:
        md += [f"**{fs.BANNER}.** Re-run this script when the remaining runs land; pass --final only for the paper version.", ""]
    md += [f"- **{n}**: {c}" for n, c in idx]
    if skipped:
        md += ["", "## Not produced yet", ""] + [f"- {n}: {r}" for n, r in skipped]
    (out / "FIGURES.md").write_text("\n".join(md) + "\n")
    fs.write_tex(out, idx, "make_figures_results.tex")
    print(f"{len(idx)} figures -> {out}/ | tables -> {tdir}/supp_*.tex | numbers -> {A}/ | skipped {len(skipped)}")


if __name__ == "__main__":
    main()
