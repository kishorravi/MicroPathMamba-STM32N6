"""Fig. 1 of the paper: the MicroPathMamba architecture, with the matrix-form (SSD) mixer as an inset.

Drawn from the model definition in models/micropathmamba.py (no data needed).
python scripts/arch_diagram.py [--out paper/figures]
Writes fig00_architecture.pdf/.png and figures/arch_diagram.tex (an \\IfFileExists figure block).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
from figstyle import plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

CNN, SSM, HEAD, IO, OPS = "#d7f2ea", "#dbe8fb", "#efe9fc", "#f2f2f2", "#fff1e6"
EDGE = {CNN: "#00a383", SSM: "#257de0", HEAD: "#6a4ce2", IO: "#888888", OPS: "#f47230"}


def box(ax, x, y, w, h, text, fc, fs_=6.6, bold=False, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", fc=fc,
                                ec=EDGE.get(fc, "#888"), lw=.9))
    ax.text(x + w / 2, y + h / 2 + (0.012 if sub else 0), text, ha="center", va="center", fontsize=fs_,
            fontweight="bold" if bold else "normal", color=fs.INK)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.022, sub, ha="center", va="center", fontsize=5.2, color=fs.INK2)


def arrow(ax, x0, y0, x1, y1, **kw):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=.8,
                                 color=kw.pop("color", fs.INK2), shrinkA=0, shrinkB=0, **kw))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    fs.setup()
    fig = plt.figure(figsize=(fs.DOUBLE, 3.9))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # ---------------- top row: the network ----------------
    y, h = 0.78, 0.115
    stages = [  # (label, sub, colour, width)
        ("H&E patch", "224×224×3", IO, .075),
        ("Stem + IR 1–2", "112→56, 24 ch", CNN, .085),
        ("IR stage 3", "28×28, 32 ch", CNN, .075),
        ("IR stage 4", "14×14, 96 ch", CNN, .075),
        ("IR stage 5", "7×7, 320 ch", CNN, .075),
        ("1×1 proj.", "320→160", CNN, .065),
        ("SSD-Mamba\nblock ×2", "49 tokens, 160 ch", SSM, .1),
        ("1×1 conv\n+ GAP + FC", "320 → 9 classes", HEAD, .085),
        ("Tissue class", "9 classes", IO, .075),
    ]
    gap = (1 - 0.02 - sum(s[3] for s in stages)) / (len(stages) - 1)
    x = 0.01; xs = []
    for lab, sub, c, w in stages:
        box(ax, x, y, w, h, lab, c, fs_=6.0, sub=sub); xs.append((x, w)); x += w + gap
    for (x0, w0), (x1, _) in zip(xs[:-1], xs[1:]):
        arrow(ax, x0 + w0, y + h / 2, x1, y + h / 2)
    # brace over the backbone
    bx0, bx1 = xs[1][0], xs[5][0] + xs[5][1]
    ax.plot([bx0, bx0, bx1, bx1], [y + h + .02, y + h + .035, y + h + .035, y + h + .02], color=EDGE[CNN], lw=.8)
    ax.text((bx0 + bx1) / 2, y + h + .045, "ImageNet-pretrained MobileNetV2-1.0 (inverted residuals, BatchNorm, ReLU6): convolution only",
            ha="center", va="bottom", fontsize=6, color=EDGE[CNN])
    sx, sw = xs[6]
    ax.text(sx + sw / 2, y + h + .045, "", fontsize=6)

    # ---------------- block detail (left of inset) ----------------
    by, bh = 0.07, 0.6
    bx, bw = 0.01, 0.2
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.004,rounding_size=0.015", fc="white",
                                ec=EDGE[SSM], lw=1, ls="--"))
    ax.text(bx + bw / 2, by + bh - .03, "SSD-Mamba block", ha="center", fontsize=7, fontweight="bold", color=EDGE[SSM])
    items = [("BatchNorm", SSM), ("SSD mixer (inset)", SSM), ("⊕ residual", IO), ("BatchNorm", SSM),
             ("MLP: 1×1 conv, ReLU6, 1×1 conv", SSM), ("⊕ residual", IO)]
    yy = by + bh - .1
    for i, (t, c) in enumerate(items):
        box(ax, bx + .015, yy - .055, bw - .03, .055, t, c, fs_=5.2 if len(t) > 20 else 5.8, bold=(i == 1))
        if i < len(items) - 1:
            arrow(ax, bx + bw / 2, yy - .055, bx + bw / 2, yy - .085)
        yy -= .085
    # connector from the block in the top row to the block detail
    arrow(ax, sx + sw / 2, y - .005, bx + bw * .75, by + bh + .005, connectionstyle="arc3,rad=0", color=EDGE[SSM], ls=":")

    # ---------------- inset: SSD mixer ----------------
    ix, iw = 0.24, 0.75
    ax.add_patch(FancyBboxPatch((ix, by), iw, bh, boxstyle="round,pad=0.004,rounding_size=0.015", fc="#fbfdff",
                                ec=EDGE[SSM], lw=1))
    ax.text(ix + .012, by + bh - .03, "SSD mixer: bidirectional selective scan as one static matrix product",
            fontsize=7, fontweight="bold", color=EDGE[SSM], va="center")
    r1, r2, r3 = by + .41, by + .24, by + .065   # row baselines
    bh2 = .085
    box(ax, ix + .015, r2, .07, bh2, "x: 7×7×160", IO, fs_=5.4)
    box(ax, ix + .1, r2, .075, bh2, "1×1 in-proj", SSM, fs_=5.6, sub="160→320")
    arrow(ax, ix + .085, r2 + bh2 / 2, ix + .1, r2 + bh2 / 2)
    # SSM branch (top)
    box(ax, ix + .2, r1, .09, bh2, "DW conv + SiLU", SSM, fs_=5.6, sub="160 ch")
    box(ax, ix + .305, r1, .085, bh2, "1×1 → B, C, Δ", SSM, fs_=5.6, sub="Δ = Δmax·σ(·)")
    box(ax, ix + .405, r1, .12, bh2, "c = (Δ·A) @ triu(1)", OPS, fs_=5.6, sub="cumsum as MatMul")
    box(ax, ix + .54, r1, .118, bh2, "M = exp(−|cᵢ − cⱼ|)", OPS, fs_=5.6, sub="49×49 decay")
    box(ax, ix + .54, r2 + .005, .118, bh2 - .01, "S = C Bᵀ", OPS, fs_=5.6, sub="49×49")
    box(ax, ix + .675, r1 - .085, .065, bh2 + .085, "Y =\n(M ⊙ S)\n·(Δ ⊙ X)\n+ D·X", OPS, fs_=6, bold=True)
    arrow(ax, ix + .175, r2 + bh2 / 2, ix + .2, r1 + bh2 / 2, connectionstyle="arc3,rad=-0.25")
    arrow(ax, ix + .29, r1 + bh2 / 2, ix + .305, r1 + bh2 / 2)
    arrow(ax, ix + .39, r1 + bh2 / 2, ix + .405, r1 + bh2 / 2)
    arrow(ax, ix + .525, r1 + bh2 / 2, ix + .54, r1 + bh2 / 2)
    arrow(ax, ix + .3475, r1, ix + .54, r2 + bh2 / 2, connectionstyle="arc3,rad=0.25")
    arrow(ax, ix + .658, r1 + bh2 / 2, ix + .675, r1 + bh2 / 2 - .01)
    arrow(ax, ix + .658, r2 + bh2 / 2, ix + .675, r2 + bh2 / 2 + .03)
    # symmetric branch (bottom)
    box(ax, ix + .2, r3, .09, bh2, "DW conv + SiLU", SSM, fs_=5.6, sub="160 ch, no SSM")
    arrow(ax, ix + .175, r2 + bh2 / 2, ix + .2, r3 + bh2 / 2, connectionstyle="arc3,rad=0.25")
    box(ax, ix + .5, r3, .158, bh2, "concat → 1×1 out-proj → BN", SSM, fs_=5.4, sub="320→160, to residual")
    arrow(ax, ix + .29, r3 + bh2 / 2, ix + .5, r3 + bh2 / 2)
    arrow(ax, ix + .7075, r1 - .085, ix + .63, r3 + bh2, connectionstyle="arc3,rad=-0.2")
    ax.text(ix + .015, by + .03, "ops: MatMul · Mul · Sub · Abs · Exp · Sigmoid; no Loop / Scan / CumSum / custom CUDA kernel",
            fontsize=5.4, va="center", color=EDGE[OPS], style="italic")

    # legend
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=CNN, ec=EDGE[CNN], label="Convolutional (NPU-friendly)"),
                       Patch(fc=SSM, ec=EDGE[SSM], label="SSD-Mamba layers"),
                       Patch(fc=OPS, ec=EDGE[OPS], label="Matrix-form selective scan"),
                       Patch(fc=HEAD, ec=EDGE[HEAD], label="Classifier head")],
              loc="lower center", bbox_to_anchor=(.5, -.005), ncol=4, fontsize=6, frameon=False)
    out = Path(a.out); idx = []
    fs.save(fig, out, "fig00_architecture", idx,
            "MicroPathMamba. An ImageNet-pretrained MobileNetV2-1.0 backbone reduces a 224×224 H&E patch to 7×7×320, "
            "a 1×1 projection maps it to 160 channels, and two SSD-Mamba blocks mix the 49 tokens globally before the classifier. "
            "Inset: the bidirectional selective scan is computed as Y = (exp(−|cᵢ − cⱼ|) ⊙ C Bᵀ)(Δ ⊙ X), with c = (Δ·A) @ triu(1), "
            "using only static MatMul, Mul, Sub, Abs, Exp and Sigmoid operators. BatchNorm replaces LayerNorm and Δ = Δmax·σ(·) "
            "replaces softplus so the graph folds and quantizes to INT8.")
    fs.write_tex(out, idx, "arch_diagram.tex")


if __name__ == "__main__":
    main()
