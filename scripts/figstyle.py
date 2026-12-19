"""Shared figure style, model names and model families for every paper figure.

Journal-ready defaults: vector PDF + 300 dpi PNG, 8-9 pt sans-serif text, colour-blind-safe
categorical colours assigned to model *families* (never to rank), plus a marker shape per family
so identity never depends on colour alone (prints in greyscale too).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
CLASS_LONG = {"ADI": "Adipose", "BACK": "Background", "DEB": "Debris", "LYM": "Lymphocytes", "MUC": "Mucus",
              "MUS": "Smooth muscle", "NORM": "Normal mucosa", "STR": "Stroma", "TUM": "Tumour epithelium"}

# run-folder name -> label used in every figure
NAMES = {
    "vmamba_t": "VMamba-T", "mambavision_t": "MambaVision-T", "mambavision_t2": "MambaVision-T2",
    "mambavision_s": "MambaVision-S", "convnextv2_t": "ConvNeXt V2-T", "swin_t": "Swin-T",
    "efficientvit_b1": "EfficientViT-B1", "resnet50": "ResNet-50", "mobilenetv4_m": "MobileNetV4-Conv-M",
    "mobilenetv3_s": "MobileNetV3-S", "mobilenetv4_s": "MobileNetV4-Conv-S", "mobileone_s0": "MobileOne-S0",
    "efficientnet_lite0": "EfficientNet-Lite0", "repvit_m0_9": "RepViT-M0.9", "fastvit_t8": "FastViT-T8",
    "micropathmamba": "MicroPathMamba (no KD)", "micropathmamba_cnn": "MicroPathMamba-CNN (no SSM)",
    "micropathmamba_tiny": "MicroPathMamba-tiny (scratch)", "micropathmamba_w15": "MicroPathMamba-w1.5",
    "efficientformerv2_s0": "EfficientFormerV2-S0",
}
FAMILY = {
    "vmamba_t": "Mamba teacher", "mambavision_t": "Mamba teacher", "mambavision_t2": "Mamba teacher",
    "mambavision_s": "Mamba teacher",
    "convnextv2_t": "CNN", "resnet50": "CNN", "mobilenetv4_m": "CNN", "mobilenetv3_s": "CNN",
    "mobilenetv4_s": "CNN", "mobileone_s0": "CNN", "efficientnet_lite0": "CNN", "repvit_m0_9": "CNN",
    "swin_t": "Transformer / hybrid", "efficientvit_b1": "Transformer / hybrid", "fastvit_t8": "Transformer / hybrid",
    "efficientformerv2_s0": "Transformer / hybrid",
}
# family -> (colour, marker). Colours: validated colour-blind-safe categorical slots.
FAMILY_STYLE = {
    "Student (ours)": ("#257de0", "*"),
    "Mamba teacher": ("#f47230", "D"),
    "CNN": ("#00b894", "o"),
    "Transformer / hybrid": ("#6a4ce2", "s"),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_CMAP = "Blues"            # sequential, one hue light -> dark
DIV_CMAP = "RdBu_r"           # diverging, neutral midpoint
MAMBA_TEACHERS = ["vmamba_t", "mambavision_t", "mambavision_t2", "mambavision_s"]
# fvcore cannot count selective-scan kernels: authors' published GMACs (marked with a dagger)
PUBLISHED_GMACS = {"vmamba_t": 4.9, "mambavision_t": 4.4, "mambavision_t2": 5.1, "mambavision_s": 7.5}
SINGLE, DOUBLE = 3.5, 7.16    # column widths (inches) for two-column journals

WATERMARK = None              # set by make_figures --demo: stamped on every figure
BANNER = None                 # set by make_figures when results are partial: small note at the top of each result figure


def base(model: str) -> str:
    return model.split("_kd-")[0]


def label(model: str) -> str:
    if "_kd-" in model:
        b, t = model.split("_kd-")
        return ("MicroPathMamba (KD)" if b == "micropathmamba" else NAMES.get(b, b) + " (KD)")
    return NAMES.get(model, model)


def family(model: str) -> str:
    return "Student (ours)" if base(model).startswith("micropathmamba") else FAMILY.get(base(model), "CNN")


def color(model: str) -> str:
    return FAMILY_STYLE[family(model)][0]


def marker(model: str) -> str:
    return FAMILY_STYLE[family(model)][1]


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.6, "lines.markersize": 5, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 110,
    })


def family_legend(ax, families=None, **kw):
    from matplotlib.lines import Line2D
    fams = families or list(FAMILY_STYLE)
    h = [Line2D([], [], ls="", marker=FAMILY_STYLE[f][1], color=FAMILY_STYLE[f][0], markersize=6, label=f)
         for f in fams]
    return ax.legend(handles=h, **kw)


def save(fig, out: Path, name: str, index: list | None = None, caption: str = ""):
    """Write <name>.pdf (vector, for LaTeX) and <name>.png (300 dpi, for Word/preview)."""
    out.mkdir(parents=True, exist_ok=True)
    if WATERMARK:
        fig.text(0.5, 0.5, WATERMARK, fontsize=26, color="#d62728", alpha=0.18, ha="center", va="center",
                 rotation=25, transform=fig.transFigure, zorder=1000)
    if BANNER and not name.startswith(("figM", "fig18")):   # Tier-B analysis is complete, not partial
        fig.text(1.005, 0.5, BANNER, fontsize=6, color="#c0392b", ha="left", va="center", rotation=90, transform=fig.transFigure,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#fdecea", ec="#c0392b", lw=0.5))
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
    if index is not None:
        index.append((name, caption))
    print("  figure", name)


def write_tex(out: Path, index: list, filename: str, rel: str = "figures"):
    """LaTeX snippet with one figure environment per figure; \\input it from the manuscript.
    Figures that do not exist yet are skipped by \\IfFileExists, so the paper always compiles."""
    lines = [f"% generated by the figure scripts in scripts/ - do not edit. Use: \\input{{{rel}/{filename}}}"]
    for name, cap in index:
        wide = "*" if not name.startswith(("fig01", "fig03", "fig09", "fig13", "figM4")) else ""
        cap_tex = (cap.replace("%", "\\%").replace("&", "\\&").replace("±", "$\\pm$").replace("≤", "$\\le$")
                   .replace("×", "$\\times$").replace("→", "$\\to$").replace("−", "$-$").replace("†", "$^\\dagger$")
                   .replace("χ²", "$\\chi^2$").replace("α", "$\\alpha$").replace("⊙", "$\\odot$").replace("ᵀ", "$^\\top$")
                   .replace("~", "$\\sim$").replace("–", "--").replace("—", "---"))
        lines += [f"\\IfFileExists{{{rel}/{name}.pdf}}{{%",
                  f"\\begin{{figure{wide}}}[t]\\centering",
                  f"\\includegraphics[width={'\\textwidth' if wide else '\\linewidth'}]{{{rel}/{name}.pdf}}",
                  f"\\caption{{{cap_tex}}}\\label{{fig:{name}}}",
                  f"\\end{{figure{wide}}}}}{{}}", ""]
    (out / filename).write_text("\n".join(lines) + "\n")
    # one snippet per figure as well, so the manuscript can place each figure where it is discussed:
    # \input{figures/tex/fig05_confusion_matrices}
    (out / "tex").mkdir(exist_ok=True)
    for k in range(len(index)):
        start = 1 + 6 * k
        (out / "tex" / f"{index[k][0]}.tex").write_text("\n".join(lines[start:start + 5]) + "\n")
