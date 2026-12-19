"""Build the hardware/tooling figures for the manuscript.

fig_board_toolchain.(pdf|png): (a) labelled block diagram of the STM32N6570-DK
(drawn here, not ST's product photo) and (b) the deployment toolchain.
fig_tool_screens.(pdf|png): real screenshots of ST Edge AI Model Bench runs and an
excerpt of the ST Edge AI Core analyze report. Account name was replaced by "user"
in the page before capture; ST's board photo is cropped out.
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

D = Path(__file__).parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})

INK = "#1f2933"; NPU = "#2b6cb0"; CPU = "#6b46c1"; MEM = "#2f855a"; EXT = "#b7791f"; IO = "#718096"


def box(ax, x, y, w, h, text, ec, fc="white", fs=7.5, bold=False, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                ec=ec, fc=fc, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, p, q, txt=None, color=INK, both=False, fs=6.5, off=(0, 0.02)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>", mutation_scale=8,
                                 color=color, lw=1.0))
    if txt:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], txt, ha="center",
                va="bottom", fontsize=fs, color=color)


def board_toolchain():
    fig = plt.figure(figsize=(7.2, 3.3))
    # (a) board
    ax = fig.add_axes([0.0, 0.0, 0.52, 1.0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.01, 0.97, "(a) STM32N6570-DK (schematic, not to scale)", fontsize=8, fontweight="bold", va="top")
    ax.add_patch(FancyBboxPatch((0.03, 0.05), 0.94, 0.86, boxstyle="round,pad=0.01,rounding_size=0.03",
                                ec=IO, fc="#f7fafc", lw=1.0, ls="--"))
    ax.text(0.05, 0.885, "Discovery kit board", fontsize=6.5, color=IO, va="top")
    # MCU
    ax.add_patch(FancyBboxPatch((0.08, 0.30), 0.56, 0.53, boxstyle="round,pad=0.01,rounding_size=0.02",
                                ec=INK, fc="white", lw=1.4))
    ax.text(0.36, 0.80, "STM32N657X0 MCU", ha="center", va="top", fontsize=7.5, fontweight="bold")
    box(ax, 0.11, 0.58, 0.24, 0.15, "Arm Cortex-M55\n800 MHz\n(SW epochs)", CPU)
    box(ax, 0.38, 0.58, 0.23, 0.15, "Neural-ART NPU\n1 GHz\n(HW epochs)", NPU)
    box(ax, 0.11, 0.34, 0.50, 0.19,
        "On-chip SRAM (activations)\ncpuRAM2 1 MB  |  npuRAM3–6 4×448 kB\n2.75 MB usable for activations", MEM, fs=6.0)
    # external
    box(ax, 0.68, 0.62, 0.26, 0.17, "Octo-SPI flash\n128 MB\n(INT8 weights)", EXT)
    box(ax, 0.68, 0.38, 0.26, 0.17, "Hexa-SPI PSRAM\n32 MB\n(activation spill)", EXT)
    arrow(ax, (0.645, 0.70), (0.68, 0.70), both=True, color=EXT)
    arrow(ax, (0.645, 0.46), (0.68, 0.46), both=True, color=EXT)
    # IO
    box(ax, 0.08, 0.09, 0.30, 0.14, "ST-LINK/V3 (USB)\nflash + UART 115200 Bd", IO, fs=6.8)
    box(ax, 0.68, 0.09, 0.26, 0.14, "Host PC /\nST board farm", IO, fs=6.8)
    arrow(ax, (0.23, 0.23), (0.23, 0.30), both=True, color=IO)
    arrow(ax, (0.38, 0.16), (0.68, 0.16), "flash + I/O", color=IO, both=True, off=(0.0, 0.01))

    # (b) toolchain
    bx = fig.add_axes([0.54, 0.0, 0.46, 1.0]); bx.set_xlim(0, 1); bx.set_ylim(0, 1); bx.axis("off")
    bx.text(0.0, 0.97, "(b) Deployment toolchain", fontsize=8, fontweight="bold", va="top")
    steps = [
        ("PyTorch checkpoint\n(Kaggle / Colab GPU training)", IO),
        ("ONNX export, opset 17\n(static 1×3×224×224)", INK),
        ("ONNX Runtime QDQ INT8\nper-channel, 512 real patches", INK),
        ("ST Edge AI Core analyze/generate\nNeural-ART profile \"default\"", NPU),
        ("ST Edge AI Model Bench\nSTM32N6570-DK board farm\nvalidate --mode target", MEM),
    ]
    h = 0.125; y = 0.88
    for i, (t, c) in enumerate(steps):
        box(bx, 0.10, y - h, 0.80, h, t, c, fs=6.8)
        if i < len(steps) - 1:
            arrow(bx, (0.50, y - h), (0.50, y - h - 0.035))
        y -= h + 0.035
    bx.text(0.5, 0.02, "ST Edge AI Core 4.0.1 (local analyse), 4.1.0 (board runs)", ha="center",
            fontsize=6.3, color=IO)
    for ext in ("pdf", "png"):
        fig.savefig(D / f"fig_board_toolchain.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def screens():
    a = Image.open(D / "a_modelbench_overview.jpg").crop((135, 140, 915, 722))
    b = Image.open(D / "b_modelbench_memory.jpg").crop((135, 132, 915, 672))
    c = Image.open(D / "c_modelbench_history.jpg").crop((0, 140, 1280, 512))
    rep = (D.parent / "out" / "micropathmamba_int8" / "network_analyze_report.txt").read_text(
        encoding="utf-8", errors="replace").splitlines()
    excerpt = [rep[0]] + [""] + [l.replace("\t", "  ") for l in rep[1018:1031]] + [""] + rep[1045:1049]
    excerpt = [l[:104] for l in excerpt]

    fig = plt.figure(figsize=(7.2, 8.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.62, 0.95, 0.95], hspace=0.12, wspace=0.04)
    panels = [(fig.add_subplot(gs[0, :]), c, "(c) Model Bench run history (trained INT8 models, repeated sessions)"),
              (fig.add_subplot(gs[1, 0]), a, "(d) Run report and per-layer NPU/CPU time"),
              (fig.add_subplot(gs[1, 1]), b, "(e) Hardware usage and memory pools")]
    for ax, im, t in panels:
        ax.imshow(im); ax.axis("off"); ax.set_title(t, fontsize=7.5, loc="left", fontweight="bold")
    tx = fig.add_subplot(gs[2, :]); tx.axis("off")
    tx.set_title("(f) ST Edge AI Core analyze report, MicroPathMamba INT8 (excerpt)", fontsize=7.5,
                 loc="left", fontweight="bold")
    tx.text(0.0, 1.0, "\n".join(excerpt), family="DejaVu Sans Mono", fontsize=4.4, va="top",
            transform=tx.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", fc="#f7fafc", ec="#cbd5e0"))
    for ext in ("pdf", "png"):
        fig.savefig(D / f"fig_tool_screens.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    board_toolchain()
    screens()
    print("ok")

