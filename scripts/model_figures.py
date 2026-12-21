"""Figures and tables that need NO training and NO data: they describe the architectures themselves.

  figM1  SSD matrix form = selective scan: relative error vs sequence length, float64/float32, 200 trials,
         plus the decay matrix exp(-|c_i - c_j|) and the full token-mixing matrix of one head
  figM2  where the student's parameters and MACs are (stage-wise breakdown)
  figM3  ONNX operator inventory of the student and the on-device baselines (graph structure is independent
         of the weights, so random weights give the deployed graph); flags Loop/Scan/CumSum/If
  figM4  parameters vs GMACs of every timm/student model with the 4.2 MB INT8 budget
  model_complexity.csv / supp_model_complexity.tex : params, GMACs (fvcore), INT8 ONNX size of the student

python scripts/model_figures.py --out paper/figures          (CPU only, a few minutes; Mamba teachers are
                                                              added when mambavision is installed)
"""
from __future__ import annotations

import argparse
import io
import sys
import tempfile
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figstyle as fs  # noqa: E402
from figstyle import plt  # noqa: E402

warnings.filterwarnings("ignore")
STUDENT_VARIANTS = ["micropathmamba", "micropathmamba_cnn", "micropathmamba_tiny", "micropathmamba_w15"]
TIMM_MODELS = ["mobilenetv3_s", "mobilenetv4_s", "mobileone_s0", "efficientnet_lite0", "repvit_m0_9", "fastvit_t8",
               "mobilenetv4_m", "efficientvit_b1", "resnet50", "convnextv2_t", "swin_t"]
ONNX_MODELS = ["micropathmamba", "micropathmamba_cnn", "mobilenetv3_s", "mobilenetv4_s", "mobileone_s0",
               "efficientnet_lite0", "repvit_m0_9", "fastvit_t8"]
BAD_OPS = {"Loop", "Scan", "CumSum", "If", "NonZero", "Einsum"}


# ---------------------------------------------------------------- M1: SSD equivalence
def ssd_pair(L, N=16, P=8, rng=None, dtype=np.float64):
    rng = rng or np.random.default_rng(0)
    A = -np.exp(rng.normal()); dt = 0.5 / (1 + np.exp(-rng.normal(size=L)))
    B, C, X = rng.normal(size=(L, N)), rng.normal(size=(L, N)), rng.normal(size=(L, P))
    a = np.exp(dt * A)
    h = np.zeros((N, P)); yf = np.zeros((L, P))
    for t in range(L):
        h = a[t] * h + dt[t] * np.outer(B[t], X[t]); yf[t] = C[t] @ h
    g = np.zeros((N, P)); yb = np.zeros((L, P))
    for t in reversed(range(L)):
        g = (a[t + 1] * g if t + 1 < L else g) + dt[t] * np.outer(B[t], X[t]); yb[t] = C[t] @ g
    yseq = yf + yb - (np.sum(C * B, 1) * dt)[:, None] * X
    cast = lambda v: v.astype(dtype)  # noqa: E731
    tri = np.triu(np.ones((L, L), dtype))
    c = cast(dt * A) @ tri
    M = np.exp(-np.abs(c[:, None] - c[None, :]))
    ymat = (M * (cast(C) @ cast(B).T)) @ (cast(dt)[:, None] * cast(X))
    return np.abs(yseq - ymat).max() / np.abs(yseq).max(), M, M * (C @ B.T), dt


def fig_ssd(out, idx):
    Ls = [7, 16, 25, 49, 100, 196]
    rows = []
    for L in Ls:
        for dt_ in (np.float64, np.float32):
            errs = [ssd_pair(L, rng=np.random.default_rng(s), dtype=dt_)[0] for s in range(200 if L <= 49 else 40)]
            rows.append(dict(L=L, dtype=dt_.__name__, median=np.median(errs), max=np.max(errs), n=len(errs)))
    df = pd.DataFrame(rows); df.to_csv(out / "ssd_equivalence_error.csv", index=False)
    _, M, mix, dt = ssd_pair(49, rng=np.random.default_rng(3))
    fig, ax = plt.subplots(1, 3, figsize=(fs.DOUBLE, 2.5), gridspec_kw=dict(width_ratios=[1.25, 1, 1]), layout="constrained")
    for dt_, col, mk in (("float64", "#257de0", "o"), ("float32", "#f47230", "s")):
        d = df[df.dtype == dt_]
        ax[0].plot(d.L, d["median"], marker=mk, color=col, label=f"{dt_} median")
        ax[0].fill_between(d.L, d["median"] / 10, d["max"], color=col, alpha=.15, lw=0)
        ax[0].plot(d.L, d["max"], ls=":", color=col, lw=1, label=f"{dt_} worst")
    ax[0].axvline(49, color=fs.INK2, lw=.8, ls="--"); ax[0].text(51, 1e-12, "7×7 = 49 tokens\n(deployed)", fontsize=6)
    ax[0].set(xscale="log", yscale="log", xlabel="Sequence length L", ylabel="max relative error vs. scan",
              title="SSD matrix form vs. scan")
    ax[0].legend(fontsize=5.5, loc="center left")
    im = ax[1].imshow(M, cmap=fs.SEQ_CMAP, vmin=0, vmax=1); ax[1].grid(False)
    ax[1].set(title="Decay exp(−|cᵢ − cⱼ|)", xlabel="source token j", ylabel="target token i")
    fig.colorbar(im, ax=ax[1], fraction=.046, pad=.03)
    v = np.abs(mix).max()
    im = ax[2].imshow(mix, cmap=fs.DIV_CMAP, vmin=-v, vmax=v); ax[2].grid(False)
    ax[2].set(title="Mixing matrix (decay ⊙ C Bᵀ)", xlabel="source token j")
    fig.colorbar(im, ax=ax[2], fraction=.046, pad=.03)
    for i, a in enumerate(ax):
        a.text(-.18, 1.0, "abc"[i], transform=a.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")
    fs.save(fig, out, "figM1_ssd_equivalence", idx, "(a) The NPU-friendly matrix form of the bidirectional selective scan reproduces the sequential recurrence to machine precision (float64) and to ~1e-6 in float32 for every sequence length (median and worst over random draws); (b) decay matrix and (c) full token-mixing matrix of one head for a random 49-token input.")


# ---------------------------------------------------------------- M2: parameter / MAC breakdown
def student_breakdown(out, idx):
    import torch
    from fvcore.nn import FlopCountAnalysis
    from models import build_model
    m = build_model("micropathmamba", 9, pretrained=False).eval()
    fl = FlopCountAnalysis(m, torch.randn(1, 3, 224, 224)).unsupported_ops_warnings(False).uncalled_modules_warnings(False)
    bym = fl.by_module()
    groups = {}
    stages = [f"features.blocks.{i}" for i in range(7)]
    for i, s in enumerate(stages):
        groups[f"MNv2 stage {i}"] = [s]
    groups["MNv2 stem"] = ["features.conv_stem", "features.bn1"]
    groups["1×1 projection"] = ["proj"]
    groups["SSD-Mamba block 1"] = ["ssm.0"]; groups["SSD-Mamba block 2"] = ["ssm.1"]; groups["head"] = ["head"]
    named = dict(m.named_modules())
    rows = []
    for g, mods in groups.items():
        mods = [x for x in mods if x in named]
        if not mods:
            continue
        p = sum(sum(q.numel() for q in named[x].parameters()) for x in mods)
        mac = sum(bym.get(x, 0) for x in mods)
        rows.append(dict(part=g, params_M=p / 1e6, gmacs=mac / 1e9))
    df = pd.DataFrame(rows)
    order = ["MNv2 stem"] + [f"MNv2 stage {i}" for i in range(7)] + ["1×1 projection", "SSD-Mamba block 1", "SSD-Mamba block 2", "head"]
    df = df.set_index("part").loc[[o for o in order if o in set(df.part)]].reset_index()
    tot_p = sum(p.numel() for p in m.parameters()) / 1e6; tot_m = fl.total() / 1e9
    df.to_csv(out / "student_param_mac_breakdown.csv", index=False)
    # SSM matmul MACs fvcore may miss (elementwise exp/abs are not MACs)
    fig, ax = plt.subplots(1, 2, figsize=(fs.DOUBLE, 2.4), sharey=True)
    y = np.arange(len(df))
    col = ["#257de0" if "SSD" in p else ("#6a4ce2" if p in ("1×1 projection", "head") else "#00b894") for p in df.part]
    ax[0].barh(y, df.params_M, color=col); ax[1].barh(y, df.gmacs * 1000, color=col)
    for i, r in df.iterrows():
        ax[0].text(r.params_M, i, f" {r.params_M / tot_p * 100:.0f}%", va="center", fontsize=6)
        ax[1].text(r.gmacs * 1000, i, f" {r.gmacs / tot_m * 100:.0f}%", va="center", fontsize=6)
    ax[0].set_yticks(y, df.part); ax[0].invert_yaxis()
    ax[0].set(xlabel=f"Parameters (M) — total {tot_p:.2f} M"); ax[1].set(xlabel=f"MMACs — total {tot_m * 1000:.0f} MMACs")
    for a in ax:
        a.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax[1].legend(handles=[Patch(color="#00b894", label="MobileNetV2 backbone (NPU conv)"), Patch(color="#257de0", label="SSD-Mamba (MatMul/Exp)"),
                          Patch(color="#6a4ce2", label="projection / head")], fontsize=6, loc="lower right")
    fs.save(fig, out, "figM2_student_param_mac_breakdown", idx, "Where MicroPathMamba's parameters and multiply-accumulates are: the two SSD-Mamba blocks on 49 tokens add global token mixing for a small share of the compute.")
    return tot_p, tot_m


# ---------------------------------------------------------------- M3/M4: ONNX ops, complexity
def export_ops(name, tmp):
    import onnx
    import torch
    from timm.utils import reparameterize_model
    from models import build_model
    m = reparameterize_model(build_model(name, 9, pretrained=False).eval())
    f = Path(tmp) / f"{name}.onnx"
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            torch.onnx.export(m, torch.randn(1, 3, 224, 224), f, input_names=["input"], output_names=["logits"],
                              opset_version=17, do_constant_folding=True, dynamo=False)
    g = onnx.load(f)
    return Counter(n.op_type for n in g.graph.node), f


def int8_size(fp32: Path):
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class R(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"input": np.random.randn(1, 3, 224, 224).astype(np.float32)} for _ in range(4)])

        def get_next(self):
            return next(self.it, None)
    pre = fp32.with_name(fp32.stem + "_pre.onnx"); q = fp32.with_name(fp32.stem + "_int8.onnx")
    quant_pre_process(str(fp32), str(pre))
    quantize_static(str(pre), str(q), R(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
    return q.stat().st_size / 1e6


def fig_ops_and_complexity(out, idx, tables):
    import torch
    from fvcore.nn import FlopCountAnalysis
    from models import build_model
    ops, rows = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        for name in ONNX_MODELS:
            try:
                c, f = export_ops(name, tmp); ops[name] = c
                r = dict(model=name, onnx_nodes=sum(c.values()), onnx_fp32_MB=f.stat().st_size / 1e6,
                         bad_ops=",".join(sorted(BAD_OPS & set(c))) or "none")
                if name.startswith("micropathmamba"):
                    r["onnx_int8_MB"] = int8_size(f)
                rows.append(r); print("  onnx", name, r)
            except Exception as e:  # noqa: BLE001
                print("  onnx failed", name, e)
    onnx_df = pd.DataFrame(rows).set_index("model")
    allops = sorted({o for c in ops.values() for o in c}, key=lambda o: -sum(c.get(o, 0) for c in ops.values()))
    mat = pd.DataFrame([[ops[m].get(o, 0) for o in allops] for m in ops], index=[fs.label(m) if m != "micropathmamba" else "MicroPathMamba" for m in ops], columns=allops)
    mat.to_csv(out / "onnx_operator_counts.csv")
    fig, ax = plt.subplots(figsize=(fs.DOUBLE, .3 * len(mat) + 1.3))
    im = ax.imshow(np.log10(mat.values + 1), cmap=fs.SEQ_CMAP, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=5.5, color="white" if np.log10(v + 1) > np.log10(mat.values.max() + 1) * .6 else fs.INK)
    ax.set_xticks(range(len(allops)), allops, rotation=60, ha="right", fontsize=6)
    for t in ax.get_xticklabels():
        if t.get_text() in BAD_OPS:
            t.set_color("#ec4647"); t.set_fontweight("bold")
    ax.set_yticks(range(len(mat)), mat.index); ax.grid(False)
    ax.set_title("ONNX operators in the exported inference graphs (opset 17, re-parameterised; red = dynamic/control-flow)", fontsize=7.5)
    fs.save(fig, out, "figM3_onnx_operator_inventory", idx, "Operator inventory of the exported static-shape ONNX graphs (batch 1, 224×224). The student adds only MatMul, Mul, Sub, Abs, Exp, Sigmoid, Transpose and reshaping ops to the convolutional backbone: no Loop, Scan, CumSum, If or Einsum. Which of these the NPU executes is measured in the Tier B analysis.")

    cx = []
    for name in STUDENT_VARIANTS + TIMM_MODELS + ["mambavision_t", "mambavision_t2", "mambavision_s"]:
        try:
            m = build_model(name, 9, pretrained=False).eval()
            from timm.utils import reparameterize_model
            m = reparameterize_model(m)   # deployed graph (MobileOne/FastViT/RepViT branches folded)
        except Exception as e:  # noqa: BLE001
            print("  skip", name, type(e).__name__); continue
        p = sum(q.numel() for q in m.parameters()) / 1e6
        try:
            g = FlopCountAnalysis(m, torch.randn(1, 3, 224, 224)).unsupported_ops_warnings(False).uncalled_modules_warnings(False).total() / 1e9
        except Exception:  # noqa: BLE001
            g = np.nan
        g = fs.PUBLISHED_GMACS.get(name, g)
        cx.append(dict(model=name, params_M=round(p, 3), gmacs=round(g, 3), int8_weights_MB=round(p, 2), fp32_MB=round(p * 4, 2)))
        print("  complexity", cx[-1])
    cdf = pd.DataFrame(cx).set_index("model").join(onnx_df, how="left")
    cdf.to_csv(out / "model_complexity.csv")
    fig, ax = plt.subplots(figsize=(fs.SINGLE + .3, 2.6))
    hide = {"micropathmamba_cnn", "micropathmamba_tiny", "micropathmamba_w15", "swin_t", "resnet50"}
    for name, r in cdf.iterrows():
        main = name == "micropathmamba"
        ax.scatter(r.params_M, r.gmacs, color=fs.color(name), marker=fs.marker(name), s=90 if main else (30 if fs.marker(name) == "*" else 22),
                   zorder=3, alpha=1 if main or not name.startswith("micropathmamba") else .45)
        if name not in hide:
            lab = {"micropathmamba": "MicroPathMamba", "convnextv2_t": "ConvNeXt V2-T / Swin-T / ResNet-50"}.get(name, fs.label(name))
            ax.annotate(lab, (r.params_M, r.gmacs), xytext={"convnextv2_t": (-4, 6), "mobilenetv4_m": (4, 5), "efficientvit_b1": (7, -3), "repvit_m0_9": (4, -9), "efficientnet_lite0": (5, -1),
                                                    "mobileone_s0": (-14, 6), "micropathmamba": (7, -6)}.get(name, (4, 2)), textcoords="offset points",
                        fontsize=6.5 if main else 5.5, fontweight="bold" if main else "normal", ha="right" if name == "convnextv2_t" else "left")
    ax.axvspan(0, 4.2, color="#00b894", alpha=.08, lw=0)
    ax.axvline(4.2, color="#ec4647", ls="--", lw=.9); ax.text(4.4, ax.get_ylim()[0] * 1.3 if ax.get_yscale() == "log" else .05, "4.2 MB INT8\nweights", color="#ec4647", fontsize=6)
    ax.set(xscale="log", yscale="log", xlabel="Parameters (M) ≈ INT8 weight MB", ylabel="GMACs (224×224)")
    fs.family_legend(ax, [f for f in fs.FAMILY_STYLE if any(fs.family(n) == f for n in cdf.index)], loc="upper left", fontsize=6)
    fs.save(fig, out, "figM4_params_vs_gmacs_budget", idx, "Model size and compute of every architecture at 224×224; the shaded band is what fits the STM32N6's 4.2 MB internal RAM as INT8 weights. Faded stars: student ablations (no-SSM, from-scratch, 1.5× wide). †Mamba-teacher GMACs from the authors.")
    tex = ["\\begin{tabular}{lrrrl}", "\\toprule", "Model & Params (M) & GMACs & ONNX nodes & Dynamic ops \\\\", "\\midrule"]
    for name, r in cdf.iterrows():
        nodes = "--" if pd.isna(r.get("onnx_nodes")) else f"{int(r.onnx_nodes)}"
        tex.append(f"{fs.label(name)} & {r.params_M:.2f} & {r.gmacs:.3f}{'$^\\dagger$' if name in fs.PUBLISHED_GMACS else ''} & {nodes} & {r.get('bad_ops') if isinstance(r.get('bad_ops'), str) else '--'} \\\\")
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "supp_model_complexity.tex").write_text("\n".join(tex + ["\\bottomrule", "\\end{tabular}"]) + "\n")
    return cdf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/figures")
    ap.add_argument("--tables", default="paper/tables")
    ap.add_argument("--skip-onnx", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); fs.setup(); idx = []
    fig_ssd(out, idx)
    student_breakdown(out, idx)
    if not a.skip_onnx:
        fig_ops_and_complexity(out, idx, Path(a.tables))
    (out / "FIGURES_MODEL.md").write_text("# Architecture figures (scripts/model_figures.py; no data or training needed)\n\n"
                                          + "\n".join(f"- **{n}**: {c}" for n, c in idx) + "\n")
    fs.write_tex(out, idx, "model_figures_arch.tex")
    print(f"{len(idx)} figures -> {out}/")


if __name__ == "__main__":
    main()
