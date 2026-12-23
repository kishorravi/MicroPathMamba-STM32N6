"""Compare the numbers in the manuscript text with values recomputed from the source results.

python scripts/check_prose.py [--out provenance/prose_report.md]
python scripts/check_prose.py --eaai          # the EAAI submission version in paper/eaai/

Each claim below is a piece of manuscript text with {} in place of every number, plus the values that must stand
there. The values are computed from predictions/, stm32/ and provenance/, never typed in. A number matches when the
recomputed value rounds to the printed one. The script exits with status 1 when

  * a number differs from its source,
  * a claim's text is no longer in the manuscript (the sentence changed, so the claim must be updated), or
  * the highlights, abstract or conclusion contain a number, or a number written as a word, without a claim.

In Results and Discussion, numbers without a claim are listed in the report and do not fail the run.
"""
import argparse
import csv
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest, ttest_rel
from sklearn import metrics as skm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_numbers import ece, nll, temp_scale  # noqa: E402

KD, NOKD, CNN, TINY = "micropathmamba_kd-mambavision_t", "micropathmamba", "micropathmamba_cnn", "micropathmamba_tiny"
MVT, MVT2, MVS, CNX = "mambavision_t", "mambavision_t2", "mambavision_s", "convnextv2_t"
EFF, MN4, MN4M, MN3 = "efficientnet_lite0", "mobilenetv4_s", "mobilenetv4_m", "mobilenetv3_s"
REP, FAST, ONE, EVIT = "repvit_m0_9", "fastvit_t8", "mobileone_s0", "efficientvit_b1"
SWIN, R50 = "swin_t", "resnet50"
ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM = range(9)
BOOT = 0.06          # tolerance (points) for bootstrap limits, which move with the random draw
WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


# ------------------------------------------------------------------ sources
@lru_cache(None)
def _load(kind, name):
    p = ROOT / "predictions"
    z = np.load({"ext": p / "fold0_seed1" / name / "f0_s1/ext_preds.npz",
                 "val": p / "fold0_seed1" / name / "f0_s1/val_preds.npz",
                 "onnx": p / "onnx" / name / "preds.npz"}[kind])
    return z["probs"].astype(np.float64), z["labels"]


def models():
    return sorted(d.name for d in (ROOT / "predictions/fold0_seed1").iterdir() if d.is_dir())


Y = _load("ext", KD)[1]
def P(m, kind="ext"): return _load(kind, m)[0]                                     # noqa: E302, E704
def pred(m, kind="ext"): return P(m, kind).argmax(1)                               # noqa: E302, E704
def acc(m, kind="ext"): return 100 * float((pred(m, kind) == _load(kind, m)[1]).mean())   # noqa: E302, E704
def q(m): return acc(m, "onnx")                                                    # noqa: E302, E704
def f1(m, kind="ext"): return skm.f1_score(Y, pred(m, kind), average="macro")      # noqa: E302, E704
def mcc(m, kind="ext"): return skm.matthews_corrcoef(Y, pred(m, kind))             # noqa: E302, E704
def auc(m, kind="ext"): return skm.roc_auc_score(Y, P(m, kind), multi_class="ovr") if kind != "ext" else None  # noqa: E302, E704, E501
def cls_f1(m): return skm.f1_score(Y, pred(m), average=None)                       # noqa: E302, E704
def cm(m, kind="ext"): return skm.confusion_matrix(Y, pred(m, kind), labels=range(9))     # noqa: E302, E704
def sens(m, c): x = cm(m); return 100 * x[c, c] / x[c].sum()                       # noqa: E302, E702, E704
def conf(m): return P(m).max(1)                                                    # noqa: E302, E704
def drop(m): return acc(m, "val") - acc(m)                                         # noqa: E302, E704


def discordant(a, b, ka="ext", kb="ext"):
    """Patches only a gets right, patches only b gets right, exact McNemar p."""
    x, y = pred(a, ka) == Y, pred(b, kb) == Y
    n10, n01 = int((x & ~y).sum()), int((~x & y).sum())
    return n10, n01, binomtest(min(n10, n01), n10 + n01, 0.5).pvalue if n10 + n01 else 1.0


def holm(raw):
    adj, run = {}, 0.0
    for k, (key, p) in enumerate(sorted(raw.items(), key=lambda t: t[1])):
        run = max(run, (len(raw) - k) * p)
        adj[key] = min(1.0, run)
    return adj


@lru_cache(None)
def holm_pairs():
    ms = models()
    return holm({frozenset((a, b)): discordant(a, b)[2] for i, a in enumerate(ms) for b in ms[i + 1:]})


def p_pair(a, b): return holm_pairs()[frozenset((a, b))]                           # noqa: E302, E704


@lru_cache(None)
def holm_student():
    return holm({m: discordant(KD, m)[2] for m in models() if m != KD})


@lru_cache(None)
def boot(a, b=None, what="acc"):
    rng, n = np.random.default_rng(0), len(Y)
    if what == "acc":
        d = (pred(a) == Y).astype(float) - (pred(b) == Y)
        return tuple(100 * np.percentile([d[rng.integers(0, n, n)].mean() for _ in range(5000)], [2.5, 97.5]))
    pa, v = pred(a), []
    for _ in range(2000):
        c = np.bincount(9 * Y[i := rng.integers(0, n, n)] + pa[i], minlength=81).reshape(9, 9)
        v.append(np.mean(2 * np.diag(c) / (c.sum(0) + c.sum(1))))
    return tuple(np.percentile(v, [2.5, 97.5]))


@lru_cache(None)
def temperature(m):
    p, y = _load("val", m)
    return float(minimize_scalar(lambda t: nll(temp_scale(p, t), y), bounds=(0.05, 20), method="bounded").x)


def scaled(m): return temp_scale(P(m), temperature(m))                             # noqa: E302, E704


def history(m):
    with open(ROOT / "predictions/fold0_seed1" / m / "f0_s1/history.csv") as fh:
        h = list(csv.DictReader(fh))
    h = [r for r in h if r["val_loss"]]          # an epoch whose loss was NaN is stored as an empty cell
    best = min(h, key=lambda r: float(r["val_loss"]))
    return dict(best=int(best["epoch"]), last=int(h[-1]["epoch"]), loss=[float(r["val_loss"]) for r in h])


def selective(m, cov):
    o = np.argsort(-conf(m))
    ok = (pred(m) == Y)[o]
    return 100 * ok[:int(round(cov * len(Y)))].mean()


def aurc(m):
    ok = (pred(m) == Y)[np.argsort(-conf(m))]
    return float(np.mean(1 - np.cumsum(ok) / np.arange(1, len(Y) + 1)))


def table_csv(path, key):
    with open(ROOT / path) as fh:
        return {r[key]: r for r in csv.DictReader(fh)}


COMPLEX = table_csv("provenance/complexity/model_complexity.csv", "model")
TIERB = table_csv("stm32/tierB_analyze/tierB_int8_small.csv", "model")
MVB = table_csv("stm32/tierB_analyze/tierB_mambavision.csv", "model")
BOARD = table_csv("provenance/board/baselines_trained_pooled_2026-12-20.csv", "model")
ABL = table_csv("provenance/board/ablation_board_pooled.csv", "variant")
ARCH = table_csv("provenance/board/archonly_modelbench_2026-12-19.csv", "model")
STAIN = table_csv("provenance/stain/stain_robustness_dF1_wide.csv", "model")
_pool = json.loads((ROOT / "stm32/board_repeated/pooled_latency.json").read_text())
STU, STU8, CNNB = (next(x for x in _pool if t in x["config"]) for t in ("FP32 decay", "all-INT8", "no SSM"))
_notes = json.loads((ROOT / "provenance/board/stm32_measurements_final.json").read_text())["deployability"]
_pool_note = json.loads((ROOT / "provenance/board/stm32_measurements_final.json").read_text())["_tierB_source"]
_cpu, _k, _kb = map(float, re.search(r"cpuRAM2 (\d+) MB \+ npuRAM3-6 (\d+)x(\d+) kB", _pool_note).groups())
POOL_MB = _cpu + _k * _kb / 1024
NOTE = {k: _notes[k]["_note"].replace(",", "") for k in ("vmamba_t", "mambavision_t")}


def params(m): return float(COMPLEX[m]["params_M"])                                # noqa: E302, E704
def gmacs(m): return float(COMPLEX[m]["gmacs"])                                    # noqa: E302, E704
def tb(m, k): return float(TIERB[m + "_int8"][k])                                  # noqa: E302, E704
def ms(m): return float(BOARD[m]["mean_ms"])                                       # noqa: E302, E704
def abl(v): return float(ABL["micropathmamba" + v]["mean_ms"])                     # noqa: E302, E704
def st(m, k): return float(STAIN[m][k])                                            # noqa: E302, E704
def note(m, pat): return float(re.search(pat, NOTE[m])[1])                         # noqa: E302, E704


@lru_cache(None)
def paired_stain(a, b, cond):
    """Drop difference a minus b with its 95% limits, from the robustness analysis."""
    with open(ROOT / "provenance/stain/paired_drop_differences.csv") as fh:
        for r in csv.DictReader(fh):
            if r["condition"] == cond and {r["A"], r["B"]} == {a, b}:
                d, lo, hi = float(r["diff"]), float(r["ci_lo"]), float(r["ci_hi"])
                return (d, lo, hi) if r["A"] == a else (-d, -hi, -lo)
    raise KeyError((a, b, cond))


@lru_cache(None)
def grid():
    """Per-run accuracies of the multi-fold, multi-seed runs."""
    text, out = (ROOT / "provenance/interim/final_grid_results.md").read_text(), {}
    for part, head in (("grid", "## Three folds x three seeds"), ("f0", "## Fold 0, seeds 1-3"), ("int8", "## INT8")):
        t = {}
        for line in text.split(head)[1].split("\n## ")[0].splitlines():
            c = [x.strip() for x in line.split("|")[1:-1]]
            if len(c) > 1 and re.match(r"[\d.]+$", c[1]):
                t[c[0]] = np.array([float(x) if re.match(r"[\d.]+$", x) else np.nan for x in c[1:]])
        out[part] = t
    return out


def G(name):
    return next(v for k, v in grid()["grid"].items() if k.startswith(name))


def F(name): return grid()["f0"][name]                                             # noqa: E302, E704
def I8(name, col=0): return grid()["int8"][name][col]                              # noqa: E302, E704
def sd(v): return v.std(ddof=1)                                                    # noqa: E302, E704


S_, C_, E_, M_, R_ = "MicroPathMamba (student)", "MicroPathMamba-CNN", "EfficientNet-Lite0", "MobileNetV4-Conv-S", "RepViT-M0.9"
def fold_range(name, f): v = G(name)[3 * f:3 * f + 3]; return v.min(), v.max()     # noqa: E302, E702, E704
def dp(name): return (G(name) - G(S_)).mean()                                      # noqa: E302, E704
def pt(name): return ttest_rel(G(name), G(S_)).pvalue                              # noqa: E302, E704
def df0(name): return (F(name) - F("Student")).mean()                              # noqa: E302, E704


ABLATIONS = [k for k in grid()["f0"] if k != "Student"]
CORE_W = (0.25, 0.28)            # W, mean core-rail power during inference (Bonazzi et al. 2026), stated in the text
IDLE_W = (0.065, 0.118)          # W above idle, same source
def mj(t, w): return t * w                                                         # noqa: E302, E704
def adi_mus(m, kind="ext"): return int(cm(m, kind)[ADI, MUS])                      # noqa: E302, E704


LIGHT = [MN3, MN4, ONE, EFF, REP, FAST]
KD8, NK8, CNN8 = "student_int8", "student_nokd_int8", "micropathmamba_cnn_int8"
KD32, NK32 = KD + "_fp32", NOKD + "_fp32"
RANGE = {k: (lambda k=k: [st(m, k) for m in STAIN]) for k in ("hed_0.01", "hsv", "hed_0.04")}


def kl_to_teacher(m):
    t, s = np.clip(P(MVT), 1e-12, 1), np.clip(P(m), 1e-12, 1)
    return float((t * np.log(t / s)).sum(1).mean())


def mean_top_at_tau(m, tau, kind="val"):
    p = np.clip(P(m, kind), 1e-12, 1) ** (1 / tau)
    return float((p.max(1) / p.sum(1)).mean())


def without_class(a, b, c):
    keep = Y != c
    x, y = (pred(a) == Y)[keep], (pred(b) == Y)[keep]
    n10, n01 = int((x & ~y).sum()), int((~x & y).sum())
    return 100 * (x.mean() - y.mean()), binomtest(min(n10, n01), n10 + n01, 0.5).pvalue


def biggest_confusion(m):
    c = cm(m)
    two = c + c.T
    np.fill_diagonal(two, 0)
    return np.unravel_index(two.argmax(), two.shape)


wrong_kd = (Y == ADI) & (pred(KD) == MUS)
below = lambda x: ("<", x)          # noqa: E731  printed bound: the value must be below it
near = lambda x, tol: ("~", x, tol)  # noqa: E731  bootstrap limit or a value the text gives as "about"


# ------------------------------------------------------------------ claims
def claims(eaai=False):
    vals = {m: acc(m, "val") for m in models()}
    drops = {m: drop(m) for m in models()}
    H = ("highlights", [
        ("reaches {}% INT8 accuracy on held-out", [q(NK8)]),
        ("runs in {} ms on a real", [STU["mean_ms"]]),
    ])
    A = ("abstract", [
        ("For [nine]-class colorectal", [len(np.unique(Y))]),
        ("[one] fold and seed", [1]),
        ("We propose MicroPathMamba, a {} M-parameter network", [params(NOKD)]),
        ("In INT8 it reaches {}% accuracy on CRC-VAL-HE-7K ({}% when distilled from MambaVision-T, which reaches {}%), "
         "compiles with {}% of its epochs on the NPU", [q(NK8), q(KD8), acc(MVT), tb(NOKD, "npu_epochs_pct")]),
        ("it runs in {} ± {} ms per image", [STU["mean_ms"], STU["pooled_sd_ms"]]),
        ("over [three] folds and [three] seeds the state-space stage brings no accuracy benefit over the same network "
         "without it ({} ± {}% against {} ± {}%)", [3, len(G(S_)) / 3, G(S_).mean(), sd(G(S_)), G(C_).mean(), sd(G(C_))]),
        ("energy (estimated {}--{} mJ)", [mj(STU["mean_ms"], w) for w in CORE_W]),
    ])
    if eaai:                                      # its abstract may not use undefined acronyms, so it is worded differently
        A = ("abstract", [
            ("a {}-million-parameter network", [params(NOKD)]),
            ("[nine]-class colorectal", [len(np.unique(Y))]),
            ("Training and validation used {} public image patches; testing used {} patches", [100000, len(Y)]),
            ("([one] fold and seed)", [1]),
            ("prevents {}-bit quantization", [8]),
            ("compiles with {}% of its epochs", [tb(NOKD, "npu_epochs_pct")]),
            ("With {}-bit integers it reaches {}% accuracy ({}% when distilled from the best Mamba teacher, which reaches {}%)",
             [8, q(NK8), q(KD8), acc(MVT)]),
            ("runs in {} ± {} ms per image", [STU["mean_ms"], STU["pooled_sd_ms"]]),
            ("over [three] folds and [three] seeds the state-space stage brings no accuracy benefit over the same network "
             "without it ({} ± {}% against {} ± {}%, p={})",
             [3, len(G(S_)) / 3, G(S_).mean(), sd(G(S_)), G(C_).mean(), sd(G(C_)), pt(C_)]),
            ("reach the same {}-bit accuracy", [8]),
            ("energy (estimated {}--{} mJ)", [mj(STU["mean_ms"], w) for w in CORE_W]),
        ])
    C = ("conclusion", [
        ("MicroPathMamba, a {} M-parameter network built this way, compiles for the NPU with {}% of its epochs in hardware",
         [params(NOKD), tb(NOKD, "npu_epochs_pct")]),
        ("in INT8 it reaches {}% (distilled) and {}% (undistilled) accuracy on CRC-VAL-HE-7K against {}% for MambaVision-T",
         [q(KD8), q(NK8), acc(MVT)]),
        ("runs in {} ms per inference, stable to {} ms over {} inferences",
         [STU["mean_ms"], STU["pooled_sd_ms"], STU["n_total"]]),
        ("ablation variants (within {} point of FP32)", [("<=", 1.0, max(
            abs(v[0] - F(k)[2]) for k, v in grid()["int8"].items()))]),
        ("reach the same INT8 accuracy ({}--{}%)",
         [min(q(EFF + "_int8"), q(MN4 + "_int8_best"), q(REP + "_int8_best")),
          max(q(EFF + "_int8"), q(MN4 + "_int8_best"), q(REP + "_int8_best"))]),
        ("over [three] folds and [three] seeds the SSM stage shows no accuracy benefit", [3, len(G(S_)) / 3]),
        ("Apart from the [three]-fold, [three]-seed runs of the student, its CNN ablation and [three] lightweight baselines, "
         "the results rest on [one] fold and [one] seed per model", [3, len(G(S_)) / 3, len(grid()["grid"]) - 2, 1, 1]),
    ])
    R = ("results", [
        # Tier A
        ("MambaVision-T is the most accurate model ({}%, macro-F1 {}, MCC {}), followed by MambaVision-T2 ({}%), "
         "ConvNeXt V2-T ({}%), RepViT-M0.9 ({}%), EfficientViT-B1 ({}%) and MobileNetV4-Conv-S ({}%)",
         [acc(MVT), f1(MVT), mcc(MVT), acc(MVT2), acc(CNX), acc(REP), acc(EVIT), acc(MN4)]),
        ("MambaVision-S does not improve on them ({}%)", [acc(MVS)]),
        ("p={} against MambaVision-T2, ConvNeXt V2-T and RepViT-M0.9, p={} against EfficientViT-B1",
         [min(p_pair(MVT, m) for m in (MVT2, CNX, REP)), p_pair(MVT, EVIT)]),
        ("significant against MobileNetV4-Conv-S (p={})", [p_pair(MVT, MN4)]),
        ("MobileNetV4-Conv-M is the weakest trained model ({}%)", [min(acc(m) for m in models())]),
        ("fluctuated strongly between epochs ({}--{})", [min(history(MN4M)["loss"]), max(history(MN4M)["loss"])]),
        ("The {} M-parameter MicroPathMamba-tiny, trained from scratch, reaches {}%, not significantly different from the "
         "distilled student (p={})", [params(TINY), acc(TINY), holm_student()[TINY]]),
        ("ResNet-50 reaches {}% (macro-F1 {}, MCC {}) and Swin-T {}% (macro-F1 {}, MCC {})",
         [acc(R50), f1(R50), mcc(R50), acc(SWIN), f1(SWIN), mcc(SWIN)]),
        ("although its validation accuracy ({}%)", [vals[SWIN]]),
        ("Both are significantly below MambaVision-T (p<{})", [below(max(p_pair(MVT, R50), p_pair(MVT, SWIN)))]),
        ("(p={} for ResNet-50 and {} for Swin-T)", [holm_student()[R50], holm_student()[SWIN]]),
        ("every fold-0 validation accuracy lies between {}% and {}%", [min(vals.values()), max(vals.values())]),
        ("It ranges from {} pp for MambaVision-T to {} pp for MicroPathMamba-CNN", [min(drops.values()), max(drops.values())]),
        ("smallest drops ({} and {} pp)", [drops[MVT], drops[MVT2]]),
        ("ConvNeXt V2-T, MambaVision-S and RepViT-M0.9 ({}--{} pp)",
         [f([drops[m] for m in (CNX, MVS, REP)]) for f in (min, max)]),
        ("internal accuracies of the MambaVision backbones ({}--{}%)",
         [f([vals[m] for m in (MVT, MVT2, MVS)]) for f in (min, max)]),
        ("mean top-class confidence ({}--{}%) is {} to {} points below their accuracy",
         [100 * f([conf(m).mean() for m in models()]) for f in (min, max)]
         + [f([acc(m) - 100 * conf(m).mean() for m in models()]) for f in (min, max)]),
        ("(ECE {}--{}, highest for MambaVision-T)", [f([ece(P(m), Y) for m in models()]) for f in (min, max)]),
        ("(T={}--{}) and reduces ECE to {}--{}", [f([temperature(m) for m in models()]) for f in (min, max)]
         + [f([ece(scaled(m), Y) for m in models()]) for f in (min, max)]),
        ("rises for [six] of the {} models (e.g. from {} to {} for Swin-T)",
         [sum(nll(scaled(m), Y) > nll(P(m), Y) for m in models()), len(models()), nll(P(SWIN), Y), nll(scaled(SWIN), Y)]),
        ("stroma (F1 {}--{}) and smooth muscle ({}--{})",
         [f([cls_f1(m)[c] for m in models()]) for c in (STR, MUS) for f in (min, max)]),
        ("except MobileNetV4-Conv-M (smooth muscle, {}%), with values from {}% (Swin-T), {}% (MicroPathMamba-CNN) and "
         "{}% (MambaVision-S) to {}% (MambaVision-T)",
         [sens(MN4M, MUS), sens(SWIN, STR), sens(CNN, STR), sens(MVS, STR), sens(MVT, STR)]),
        ("({} adipose patches called muscle for the CNN)", [adi_mus(CNN)]),
        # Tier B
        ("places {} MB of activations in external PSRAM", [tb(FAST, "external_activations_MB")]),
        ("only {} MB of on-chip RAM to activations", [POOL_MB]),
        ("INT8 FastViT-T8 needs {} MB of activations", [float(BOARD["FastViT-T8"]["ram_kb"]) / 1000]),
        ("MobileNetV3-Small runs {} % of its epochs", [tb(MN3, "npu_epochs_pct")]),
        ("MicroPathMamba needs {} MB of weights and {} MB of activations, and {} % of its {} epochs",
         [tb(NOKD, "weights_MB"), tb(NOKD, "activations_MB"), tb(NOKD, "npu_epochs_pct"), tb(NOKD, "epochs_total")]),
        ("runs in {} ms per image with the default graph and in {} ms with the all-INT8 decay graph ({} inferences each",
         [STU["mean_ms"], STU8["mean_ms"], STU["n_total"]]),
        ("into an {}-node graph ({} Einsum and {} Gather operators)",
         [note("mambavision_t", r"(\d+)-node"), note("mambavision_t", r"(\d+) Einsum"), note("mambavision_t", r"(\d+) Gather")]),
        ("FP32 analysis did not finish within {} h", [float(MVB["mambavision_t_fp32"]["analyze_s"]) / 3600]),
        ("to {} nodes ({} MB in FP32)", [note("vmamba_t", r"(\d+) nodes"), note("vmamba_t", r"(\d+) MB")]),
        ("onnxruntime returns a {}-node model", [note("vmamba_t", r"(\d+)-node")]),
        # Tier C
        ("distilled student goes from {}% to {}% (MCC {} to {}) and the undistilled student from {}% to {}% (MCC {} to {}); "
         "macro AUC stays at {}--{}",
         [q(KD32), q(KD8), mcc(KD32, "onnx"), mcc(KD8, "onnx"), q(NK32), q(NK8), mcc(NK32, "onnx"), mcc(NK8, "onnx")]
         + [f([auc(m, "onnx") for m in (KD32, KD8, NK32, NK8)]) for f in (min, max)]),
        ("(all-INT8 graph) changes accuracy by at most {} pp",
         [max(abs(q("student_int8_npudecay") - q(KD8)), abs(q("student_nokd_int8_npudecay") - q(NK8)))]),
        ("INT8 corrects {} and breaks {} patches for the distilled student (p={}) and corrects {} and breaks {} for the "
         "undistilled one (p={})", [*discordant(KD8, KD32, "onnx", "onnx"), *discordant(NK8, NK32, "onnx", "onnx")]),
        ("predictions agree on {}% and {}% of patches",
         [100 * (pred(KD8, "onnx") == pred(KD32, "onnx")).mean(), 100 * (pred(NK8, "onnx") == pred(NK32, "onnx")).mean()]),
        ("({} such errors become {} for the distilled student, {} become {} without distillation)",
         [adi_mus(KD32, "onnx"), adi_mus(KD8, "onnx"), adi_mus(NK32, "onnx"), adi_mus(NK8, "onnx")]),
        ("The CNN ablation ({} pp) and EfficientNet-Lite0 ({} pp)",
         [q(CNN8) - q(CNN + "_fp32"), q(EFF + "_int8") - q(EFF + "_fp32")]),
        ("MobileOne-S0 loses {} pp and FastViT-T8 {} pp, MobileNetV4-Conv-S loses {} pp, MobileNetV3-Small falls to {}%",
         [q(m + "_fp32") - q(m + "_int8") for m in (ONE, FAST, MN4)] + [q(MN3 + "_int8")]),
        ("RepViT-M0.9 reaches {}% ({} pp), MobileNetV4-Conv-S {}% ({} pp), MobileOne-S0 {}% and MobileNetV3-Small {}% ({} pp)",
         [q(REP + "_int8_best"), q(REP + "_int8_best") - q(REP + "_fp32"), q(MN4 + "_int8_best"),
          q(MN4 + "_int8_best") - q(MN4 + "_fp32"), q(ONE + "_int8_best"), q(MN3 + "_int8_best"),
          q(MN3 + "_int8_best") - q(MN3 + "_fp32")]),
        ("worse on the test set than MinMax ({}% vs. {}%)", [q(FAST + "_int8_best"), q(FAST + "_int8")]),
        ("[three] baselines (EfficientNet-Lite0 {}%, RepViT-M0.9 {}%, MobileNetV4-Conv-S {}%) match the undistilled student in "
         "INT8 ({}%) within {} pp",
         [3, q(EFF + "_int8"), q(REP + "_int8_best"), q(MN4 + "_int8_best"), q(NK8), q(NK8) - q(MN4 + "_int8_best")]),
        ("A retrained student behaves the same way ({}% to {}% with MinMax", [F("Student")[2], I8("Student")]),
        # board
        ("runs in {} ms per image (SD {} ms; {} inferences over four independent board sessions; range {}--{} ms), or {} images/s",
         [STU["mean_ms"], STU["pooled_sd_ms"], STU["n_total"], STU["min_ms"], STU["max_ms"], 1000 / STU["mean_ms"]]),
        ("The NPU accounts for {} % of the time and the Cortex-M55 for {} %", [STU["npu_pct"], STU["cpu_pct"]]),
        ("keep their {} MB of activations in on-chip NPU RAM", [float(ABL["micropathmamba"]["ram_kb"]) / 1024]),
        ("Its activations ({} MB) fit in the NPU RAMs", [float(ABL["micropathmamba"]["ram_kb"]) / 1024]),
        ("the [four] session means differ by less than {} ms",
         [STU["sessions"], ("<", max(np.ptp(x["session_means"]) for x in _pool))]),
        ("Latency varies by less than {} % within a model",
         [("<", max([100 * float(b["sd_ms"]) / float(b["mean_ms"]) for b in BOARD.values()]
                    + [100 * x["pooled_sd_ms"] / x["mean_ms"] for x in _pool]))]),
        ("non-negligible CPU share ({} % of the time", [STU["cpu_pct"]]),
        ("whereas the trained graphs need {} and {} KB", [float(BOARD[m]["ram_kb"]) for m in ("FastViT-T8", R_)]),
        ("almost no memory ({} vs. {} MB flash, {} MB RAM for both)",
         [float(ABL["micropathmamba"]["flash_kb"]) / 1000, float(ARCH["MicroPathMamba-CNN (ablation)"]["flash_kb"]) / 1000,
          float(ABL["micropathmamba"]["ram_kb"]) / 1000]),
        ("on fold 0 with one seed ({}--{} pp) was not reproduced", [q(NK8) - q(CNN8), acc(NOKD) - acc(CNN)]),
        ("with more flash ({} vs. {} MB)",
         [float(BOARD[E_]["flash_kb"]) / 1000, float(ABL["micropathmamba"]["flash_kb"]) / 1000]),
        ("that graph is {} ms slower", [STU8["mean_ms"] - STU["mean_ms"]]),
        ("runs entirely on the NPU in {} ms, so the two SSM blocks cost {} ms",
         [CNNB["mean_ms"], STU["mean_ms"] - CNNB["mean_ms"]]),
        ("cosine similarity of the logits is {} (FP32 decay), {} (INT8 decay) and {} (CNN)", [STU["cos"], STU8["cos"], CNNB["cos"]]),
        ("{}--{} mJ per inference on the core rail ({}--{} mJ above idle) for MicroPathMamba with the default graph ({} ms), "
         "{}--{} mJ ({}--{} mJ) with the all-INT8 decay graph ({} ms) and {}--{} mJ ({}--{} mJ) for the CNN ablation ({} ms)",
         [v for b in (STU, STU8, CNNB) for v in (*[mj(b["mean_ms"], w) for w in CORE_W + IDLE_W], b["mean_ms"])]),
        ("(cosine {}--{} for the baselines)", [f(float(b["cos"]) for b in BOARD.values()) for f in (min, max)]),
        ("to within about {} % for MobileOne-S0, MobileNetV4-Conv-S, EfficientNet-Lite0 and the CNN ablation, was {} % higher for "
         "MobileNetV3-Small, and clearly overestimated FastViT-T8 ({} vs. {} ms) and RepViT-M0.9 ({} vs. {} ms): with synthetic "
         "calibration their activation buffers were larger ({} and {} KB)",
         [max(100 * abs(float(ARCH[a]["latency_ms"]) / t - 1) for a, t in (
             ("MobileOne-S0", ms("MobileOne-S0")), ("MobileNetV4-S", ms(M_)), (E_, ms(E_)),
             ("MicroPathMamba-CNN (ablation)", CNNB["mean_ms"]))),
          100 * (float(ARCH["MobileNetV3-S"]["latency_ms"]) / ms("MobileNetV3-Small") - 1),
          float(ARCH["FastViT-T8"]["latency_ms"]), ms("FastViT-T8"), float(ARCH[R_]["latency_ms"]), ms(R_),
          float(ARCH["FastViT-T8"]["ram_kb"]), float(ARCH[R_]["ram_kb"])]),
        ("runs in {} ms (default graph), slower than the three fastest baselines ({}--{} ms), EfficientNet-Lite0 ({} ms) and "
         "FastViT-T8 ({} ms), and on par with RepViT-M0.9 ({} ms)",
         [STU["mean_ms"], ms("MobileNetV3-Small"), ms("MobileNetV4-Conv-S"), ms(E_), ms("FastViT-T8"), ms(R_)]),
        ("add {} ms over the otherwise identical CNN ablation ({} ms)",
         [STU["mean_ms"] - CNNB["mean_ms"], CNNB["mean_ms"]]),
        ("EfficientNet-Lite0 matches the undistilled student ({}% vs. {}% in INT8) at {} ms",
         [q(EFF + "_int8"), q(NK8), ms(E_)]),
        ("MobileNetV4-Conv-S reaches {}% at {} ms, about a third of the student's latency, and RepViT-M0.9 {}% at {} ms",
         [q(MN4 + "_int8_best"), ms(M_), q(REP + "_int8_best"), ms(R_)]),
        # distillation
        ("trained with labels alone: {}% against {}% (paired difference {} pp, bootstrap 95% CI {}--{}; {} patches only the "
         "undistilled student gets right, {} only the distilled one; exact McNemar p={})",
         [acc(KD), acc(NOKD), acc(NOKD) - acc(KD), *[near(v, BOOT) for v in boot(NOKD, KD)], *discordant(NOKD, KD)]),
        ("removes the difference ({} pp, p={})", without_class(NOKD, KD, ADI)),
        ("labels {} adipose patches as muscle, against {} for the undistilled student and {} for the teacher; adipose recall is "
         "{}%, {}% and {}%", [adi_mus(m) for m in (KD, NOKD, MVT)] + [sens(m, ADI) for m in (KD, NOKD, MVT)]),
        ("Twenty-one of the undistilled student's {} such errors",
         [adi_mus(NOKD) if (wrong_kd & (pred(NOKD) == MUS)).sum() == 21 else float("nan")]),
        ("On these {} patches the teacher is confident and correct (mean P(ADI)={}), yet the distilled student assigns {} to muscle",
         [wrong_kd.sum(), P(MVT)[wrong_kd, ADI].mean(), P(KD)[wrong_kd, MUS].mean()]),
        ("lower top-1 agreement ({}% vs. {}%), higher KL divergence ({} vs. {}) and is wrong more often on the patches the "
         "teacher classifies correctly ({}% vs. {}% of them)",
         [100 * (pred(m) == pred(MVT)).mean() for m in (KD, NOKD)] + [kl_to_teacher(m) for m in (KD, NOKD)]
         + [100 * (pred(m) != Y)[pred(MVT) == Y].mean() for m in (KD, NOKD)]),
        ("stopped the distilled run at epoch {} with its best checkpoint from epoch {}, while the undistilled student used "
         "epoch {} of {}", [history(KD)["last"], history(KD)["best"], history(NOKD)["best"], history(NOKD)["last"]]),
        ("teacher checkpoint is from epoch {} and is less accurate than the student on the internal fold ({}% vs. {}%)",
         [history(MVT)["best"], vals[MVT], vals[NOKD]]),
        ("mean top-class probability is {} (uniform is {})", [mean_top_at_tau(MVT, 4), 1 / 9]),
        ("moves by up to {} pp between seeds of one fold, more than the {} pp difference seen here",
         [max(np.ptp(v[3 * i:3 * i + 3]) for v in grid()["grid"].values() for i in range(3)), acc(NOKD) - acc(KD)]),
        ("quantization corrects {} of the distilled student's adipose-to-muscle errors",
         [adi_mus(KD32, "onnx") - adi_mus(KD8, "onnx")]),
        # stain
        ("cost every model at most {} macro-F1 points (MicroPathMamba: {} and {})",
         [-min(RANGE["hed_0.01"]() + RANGE["hsv"]()), st(NOKD, "hed_0.01"), st(NOKD, "hsv")]),
        ("degraded all models ({} to {})", [max(RANGE["hed_0.04"]()), min(RANGE["hed_0.04"]())]),
        ("MicroPathMamba ({}) was in line with MambaVision-T ({}) and EfficientNet-Lite0 ({})",
         [st(m, "hed_0.04") for m in (NOKD, MVT, EFF)]),
        ("(quality {}: {} points, 95% CI {}--{}) and MambaVision-T ({}, {}--{})",
         [50, *paired_stain(NOKD, EFF, "jpeg_q50"), *paired_stain(NOKD, MVT, "jpeg_q50")]),
        ("less sensitive to magnification than MambaVision-T ({}, {}--{})", paired_stain(NOKD, MVT, "zoom_1.75")),
        ("to magnification ({}, {} to {}) and slightly to strong stain jitter ({}, {} to {})",
         [*paired_stain(NOKD, EFF, "zoom_1.75"), *paired_stain(NOKD, EFF, "hed_0.04")]),
        ("blur cost {} points against {} for the identical backbone without the SSD stage (difference {}, {} to {}) and {} for "
         "EfficientNet-Lite0", [-st(NOKD, "blur_s1.0"), -st(CNN, "blur_s1.0"), *paired_stain(NOKD, CNN, "blur_s1.0"),
                                -st(EFF, "blur_s1.0")]),
        ("to within {} points on every condition",
         [("<=", None, max(abs(st(a, k) - st(b, k)) for a, b in (
             (KD8, KD), ("student_int8_npudecay", KD), (NK8, NOKD), ("student_nokd_int8_npudecay", NOKD))
             for k in ("hed_0.01", "hed_0.02", "hed_0.04", "hsv", "jpeg_q50", "jpeg_q30", "blur_s1.0", "zoom_1.75")))]),
        ("Distillation halved the blur drop ({})", [st(KD, "blur_s1.0")]),
        # ablation, main run
        ("(MicroPathMamba-CNN, {} M parameters, {} GMACs) lowers held-out accuracy from {}% to {}% for the undistilled network "
         "({} pp, bootstrap 95% CI {} to {}; {} patches fixed by the SSM stage and {} broken; Holm-corrected McNemar p={}) at a "
         "cost of {} M parameters and {} GMACs",
         [params(CNN), gmacs(CNN), acc(NOKD), acc(CNN), acc(CNN) - acc(NOKD), *[near(v, BOOT) for v in boot(CNN, NOKD)],
          *discordant(NOKD, CNN)[:2], p_pair(NOKD, CNN), params(NOKD) - params(CNN), gmacs(NOKD) - gmacs(CNN)]),
        ("persists after INT8 quantization ({}% vs. {}%)", [q(CNN8), q(NK8)]),
        ("stroma sensitivity rises from {}% to {}% and adipose patches called muscle fall from {} to {}, and macro-F1 rises from "
         "{} (bootstrap 95% CI {}--{}) to {} ({}--{})",
         [sens(CNN, STR), sens(NOKD, STR), adi_mus(CNN), adi_mus(NOKD), f1(CNN), *[near(v, .0011) for v in boot(CNN, what="f1")],
          f1(NOKD), *[near(v, .0011) for v in boot(NOKD, what="f1")]]),
        ("with a {} M-parameter backbone trained from scratch ({} GMACs). It reaches {}% (macro-F1 {}), {} pp below the pretrained "
         "undistilled student (Holm p={}) and {} pp above the pretrained CNN ablation without SSM blocks (p={}), with {}% of the "
         "parameters and {}% of the GMACs",
         [params(TINY), gmacs(TINY), acc(TINY), f1(TINY), acc(NOKD) - acc(TINY), p_pair(NOKD, TINY), acc(TINY) - acc(CNN),
          p_pair(CNN, TINY), 100 * params(TINY) / params(NOKD), 100 * gmacs(TINY) / gmacs(NOKD)]),
        # multi-seed
        ("({}% for seed 1 against {}% for the undistilled student), by less than the student's own spread over the three packed "
         "seeds of fold 0 ({}--{}%)", [F("Student")[0], acc(NOKD), *fold_range(S_, 0)]),
        ("Over nine runs the student reaches {} ± {}%, the CNN ablation without SSM blocks {} ± {}%, EfficientNet-Lite0 {} ± {}%, "
         "MobileNetV4-Conv-S {} ± {}% and RepViT-M0.9 {} ± {}%",
         [f(G(n)) for n in (S_, C_, E_, M_, R_) for f in (np.mean, sd)]),
        ("by up to {} points between seeds of one fold (EfficientNet-Lite0 on fold 1: {}% to {}%; the student on fold 1: {}% to {}%)",
         [max(np.ptp(v[3 * i:3 * i + 3]) for v in grid()["grid"].values() for i in range(3)), *fold_range(E_, 1),
          *fold_range(S_, 1)]),
        ("the student is {} points above its CNN ablation (it wins {} of {} cells; paired t-test p={}), and EfficientNet-Lite0, "
         "MobileNetV4-Conv-S and RepViT-M0.9 are {}, {} and {} points above the student (p={}, {} and {})",
         [-dp(C_), (G(S_) > G(C_)).sum(), 9, pt(C_), dp(E_), dp(M_), dp(R_), pt(E_), pt(M_), pt(R_)]),
        ("EfficientNet-Lite0 is ahead in {} of {} cells", [(G(E_) > G(S_)).sum(), 9]),
        ("lie between {} (state size N={}) and {} points (N={})",
         [min(df0(k) for k in ABLATIONS), 4, max(df0(k) for k in ABLATIONS), 8]),
        ("one seed-to-seed SD ({}--{} points)", [f([sd(F(k)) for k in grid()["f0"]]) for f in (min, max)]),
        ("(by {} and {} points on average)", [df0("N=32"), df0("No decay mask")]),
        ("Removing the decay mask ({}%), the backward scan ({}%), one of the two blocks ({}%) or replacing the mixer by softmax "
         "attention ({}%)", [F(k).mean() for k in ("No decay mask", "Causal scan", "One SSM block", "Softmax attention")]),
        ("accuracy changes by {} to {} points against FP32 (student {}% to {}%, CNN ablation {}% to {}%)",
         [f([v[0] - F(k)[2] for k, v in grid()["int8"].items()]) for f in (min, max)]
         + [F("Student")[2], I8("Student"), F("No SSM blocks")[2], I8("No SSM blocks")]),
        ("changes accuracy by less than {} points", [("<", np.nanmax([abs(v[1] - v[0]) for v in grid()["int8"].values()]))]),
        ("(only {}--{}% of the time on the CPU instead of {}%). That is {}--{} ms less than the trained student and about {} ms "
         "less than the default configuration",
         [float(ABL["micropathmamba_nodecay"]["cpu_pct"]), float(ABL["micropathmamba_attn"]["cpu_pct"]), STU["cpu_pct"],
          STU["mean_ms"] - abl("_attn"), STU["mean_ms"] - abl("_nodecay"), abl("") - abl("_nodecay")]),
        ("eight heads add {}--{} ms, and one block or two heads save {}--{} ms",
         [abl("_h8") - abl(""), abl("_h8") - STU["mean_ms"], STU["mean_ms"] - abl("_h2"), abl("") - abl("_b1")]),
        ("is as accurate and {}--{} ms faster than the trained student",
         [STU["mean_ms"] - abl("_b1"), STU["mean_ms"] - abl("_nodecay")]),
        ("the {}-point benefit of the single run", [acc(NOKD) - acc(CNN)]),
        ("cuts latency to {} and {} ms", [abl("_nodecay"), abl("_attn")]),
        ("in the same architecture-only way ({} ms)", [abl("")]),
    ])
    n_err = (pred(NOKD) != Y)
    D = ("discussion", [
        ("MambaVision-T2 ({}%) is statistically indistinguishable from MambaVision-T, and MambaVision-S ({}%)", [acc(MVT2), acc(MVS)]),
        ("keeps {}% of its epochs on the NPU; on a real board one inference of the trained model takes {} ms, {} ms more than the "
         "identical CNN and {} ms more than EfficientNet-Lite0",
         [tb(NOKD, "npu_epochs_pct"), STU["mean_ms"], STU["mean_ms"] - CNNB["mean_ms"], STU["mean_ms"] - ms(E_)]),
        ("costs no FP32 accuracy on fold 0 and saves {}--{} ms on the board",
         [STU["mean_ms"] - abl("_attn"), STU["mean_ms"] - abl("_nodecay")]),
        ("does not make the board faster ({} ms)", [STU8["mean_ms"]]),
        ("adds {} points over the identical CNN and keeps them through INT8, for {} GMACs",
         [acc(NOKD) - acc(CNN), gmacs(NOKD) - gmacs(CNN)]),
        ("the student reaches {} ± {}% and the CNN ablation {} ± {}%, a paired difference of {} points",
         [G(S_).mean(), sd(G(S_)), G(C_).mean(), sd(G(C_)), -dp(C_)]),
        ("[three] of the [six] lightweight baselines lost between {} and {} points under the same plain MinMax recipe",
         [sum(q(m + "_fp32") - q(m + "_int8") > 10 for m in LIGHT), len(LIGHT)]
         + [f([q(m + "_fp32") - q(m + "_int8") for m in (MN3, MN4, REP)]) for f in (min, max)]),
        ("(MobileNetV3-Small still loses {} points", [q(MN3 + "_fp32") - q(MN3 + "_int8_best")]),
        ("are within {} points of the undistilled student", [q(NK8) - q(MN4 + "_int8_best")]),
        ("the undistilled student is {} points below MambaVision-T and the distilled one {} points below",
         [acc(MVT) - acc(NOKD), acc(MVT) - acc(KD)]),
        ("(up to {} points within one fold", [max(np.ptp(v[3 * i:3 * i + 3]) for v in grid()["grid"].values() for i in range(3))]),
        ("deferring the {}% least confident patches to a pathologist raises the undistilled student's accuracy on the remaining "
         "patches from {}% to {}% and routes {}% of its errors to review",
         [10, acc(NOKD), selective(NOKD, .9),
          100 * n_err[np.argsort(-conf(NOKD))[int(round(.9 * len(Y))):]].sum() / n_err.sum()]),
        ("{} of the undistilled student's errors have confidence above {}, against {} for the distilled student and {} for "
         "MambaVision-T", [(n_err & (conf(NOKD) > .9)).sum(), 0.9, ((pred(KD) != Y) & (conf(KD) > .9)).sum(),
                           ((pred(MVT) != Y) & (conf(MVT) > .9)).sum()]),
        ("only {}% of the distilled student's predictions exceed {}, against {}% without distillation",
         [100 * (conf(KD) > .9).mean(), 0.9, 100 * (conf(NOKD) > .9).mean()]),
        ("(AURC {} and {}), and at {}% coverage the undistilled student keeps the higher accuracy ({}% against {}%)",
         [aurc(KD), aurc(NOKD), 90, selective(NOKD, .9), selective(KD, .9)]),
        ("trained weights, {} inferences each", [STU["n_total"]]),
    ])
    return [H, A, C, R, D]


# ------------------------------------------------------------------ matching
NUM = r"[-+−]?\d(?:[\d ]*\d)?(?:\.\d+)?(?:×10\^\{?-?\d+\}?)?"
NUMRE = r"([-+−]?\d+(?:\.\d+)?(?:×10\^\{?-?\d+\}?)?|10\^\{?-\d+\}?)"
NAMES = (r"NCT-CRC-HE-100K|CRC-VAL-HE-7K|CRC100k|STM32N6570-DK|STM32N6\w*|INT8|FP32|FP16|Cortex-M55|MambaVision-T2|"
         r"MobileNetV\d(?:-\w+)*|MobileOne-S0|EfficientNet-Lite0|EfficientViT-B1|RepViT-M0\.9|FastViT-T8|ConvNeXt V2-T|"
         r"ResNet-50|Core \d\.\d\.\d|macro-F1|top-1|F1|M0\.9|fold-0|ML-?\d+")


def normalise(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\begin\{(table|figure|landscape|tabular)\}.*?\\end\{\1\}", " ", t, flags=re.S)
    t = re.sub(r"\\(cite|label|InputIfFileExists)\{[^}]*\}(\{\}\{\})?", "", t.replace(r"\citep{", r"\cite{"))
    t = re.sub(r"\\ref\{[^}]*\}|(?<=[.~ ])S\d+(?!\w)", "REF", t)       # S1, S2, ...: supplement of the EAAI version
    t = re.sub(r"\\(emph|textbf|texttt|paragraph|subsubsection|subsection|section)\*?\{([^{}]*)\}", r"\2", t)
    t = re.sub(r"(?<=\d)\\,(?=\d)", "", t)
    for a, b in ((r"\operatorname", ""), (r"\mathrm", ""), (r"\times", "×"), (r"\pm", "±"), (r"\tau", "tau"), (r"\sigma", "sigma"),
                 (r"\%", "%"), (r"\&", "&"), (r"\,", " "), (r"\ ", " "), ("~", " "), ("$", ""), (r"\item", " ")):
        t = t.replace(a, b)
    t = re.sub(r"P\(\{ADI\}\)", "P(ADI)", t)
    return re.sub(r"\s+", " ", t)


def oxford(t):
    """The EAAI version spells -ize throughout; the claims are written for manuscript.tex, which mixes -ise and -ize."""
    return re.sub(r"((?:normal|optim|initial|general|real|popular|parameter|minim|regular|anonym)i)s(?=e|ing|ation)", r"\1z", t)


def sections(eaai=False):
    t = (ROOT / ("paper/eaai/manuscript_eaai.tex" if eaai else "paper/manuscript.tex")).read_text()
    hl = (ROOT / "paper/eaai/highlights_eaai.txt").read_text().replace("%", r"\%") if eaai else None
    cut = lambda a, b: normalise(t[t.index(a):t.index(b)])      # noqa: E731
    return {"highlights": normalise(hl) if eaai else cut(r"\begin{highlights}", r"\end{highlights}").replace(r"\begin{highlights}", ""),
            "abstract": cut(r"\begin{abstract}", r"\end{abstract}").replace(r"\begin{abstract}", ""),
            "results": cut(r"\section{Results}", r"\section{Discussion}"),
            "discussion": cut(r"\section{Discussion}", r"\section{Conclusion}"),
            "conclusion": cut(r"\section{Conclusion}", r"\section*{Ethics" if eaai else r"\section*{CRediT")}


def pattern(template, eaai=False):
    template = oxford(template) if eaai else template
    words = "|".join(WORDS)
    out = ""
    for part in re.split(r"(\{\}|\[\w+\])", normalise_template(template)):
        out += NUMRE if part == "{}" else f"({words})" if re.fullmatch(r"\[\w+\]", part) else re.escape(part)
    return out.replace(r"\ ", r" ?")


def normalise_template(t):
    return re.sub(r"\s+", " ", t)


def to_float(s):
    s = s.replace("−", "-").replace("{", "").replace("}", "")
    if s in WORDS:
        return float(WORDS[s]), 0, 1.0
    if s.startswith("10^"):
        return 10.0 ** int(s[3:]), 0, 10.0 ** int(s[3:])
    mant, _, ex = s.partition("×10^")
    scale = 10.0 ** int(ex) if ex else 1.0
    return float(mant) * scale, len(mant.split(".")[1]) if "." in mant else 0, scale


def compare(printed, value):
    want, dec, scale = to_float(printed)
    half = 0.5 * 10 ** -dec * scale * 1.001
    if isinstance(value, tuple):
        if value[0] == "<":
            return value[1] < want, value[1]
        if value[0] == "<=":                      # "within x": the largest deviation must not exceed the rounded x
            return value[2] <= want + half, value[2]
        return abs(value[1] - want) <= half + value[2], value[1]
    return abs(float(value) - want) <= half, float(value)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--eaai", action="store_true", help="check paper/eaai/ instead of paper/manuscript.tex")
    a = ap.parse_args()
    text, stats, bad, lost, open_ = sections(a.eaai), {}, [], [], {}
    for sec, items in claims(a.eaai):
        body, covered, n = text[sec], [], 0
        for template, values in items:
            hits = list(re.finditer(pattern(template, a.eaai), body))
            if not hits:
                lost.append((sec, template))
                continue
            for h in hits:
                assert len(h.groups()) == len(values), f"{len(h.groups())} numbers, {len(values)} values: {template}"
                covered.append(h.span())
                for printed, value in zip(h.groups(), values):
                    ok, got = compare(printed, value)
                    n += 1
                    if not ok:
                        bad.append((sec, h[0][:90], printed, f"{got:.6g}"))
        words = "|" + r"\b(?:" + "|".join(WORDS) + r")\b" if sec in ("highlights", "abstract", "conclusion") else ""
        masked = re.sub(NAMES, lambda m: "_" * len(m[0]), body)
        left = [m for m in re.finditer(r"(?<![\w.])" + NUM + words, masked)
                if not any(s <= m.start() < e for s, e in covered)]
        stats[sec] = (n, len(left))
        open_[sec] = [body[max(0, m.start() - 45):m.end() + 25] for m in left]
    strict = [s for s in ("highlights", "abstract", "conclusion") if open_[s]]
    out = ["# Prose check", "", "Written by `scripts/check_prose.py`. Each number in the text is compared with a value recomputed "
           "from `predictions/`, `stm32/` and `provenance/`.", "",
           "| Section | Numbers checked | Mismatches | Numbers without a claim |", "|---|---|---|---|"]
    out += [f"| {s} | {n} | {sum(b[0] == s for b in bad)} | {k} |" for s, (n, k) in stats.items()]
    if bad:
        out += ["", "## Mismatches", "", "| Section | Text | Printed | Recomputed |", "|---|---|---|---|"]
        out += ["| " + " | ".join(b) + " |" for b in bad]
    if lost:
        out += ["", "## Claims whose text is not in the manuscript", ""] + [f"- {s}: `{t}`" for s, t in lost]
    if any(open_.values()):
        out += ["", "## Numbers without a claim", "", "Settings, tool versions, literature values and numbers that are not "
                "recomputed. None is allowed in the highlights, abstract or conclusion.", ""]
        out += [f"- {s}: ...{x}..." for s, v in open_.items() for x in v]
    rep = "\n".join(out) + "\n"
    print(rep)
    if a.out:
        Path(a.out).write_text(rep)
    sys.exit(1 if bad or lost or strict else 0)


if __name__ == "__main__":
    main()
