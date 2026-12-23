"""Draw the graphical abstract for the EAAI submission.

python paper/eaai/graphical_abstract.py OUT.pdf

A schematic drawn by code. Every number in it is in the abstract or in Tables 5 and 8 of the manuscript.
The journal asks for at least 1328 px width and text that is readable at 13 cm.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE, ORANGE, GREEN, INK, GREY = "#257de0", "#f47230", "#00846a", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
CM = 1 / 2.54
fig = plt.figure(figsize=(13 * CM, 5.6 * CM))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 130)
ax.set_ylim(0, 56)
ax.axis("off")


def box(x, y, w, h, colour, fill):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", ec=colour, fc=fill, lw=1))


def text(x, y, s, size=6.5, colour=INK, weight="normal", ha="center"):
    ax.text(x, y, s, fontsize=size, color=colour, weight=weight, ha=ha, va="center", linespacing=1.25)


def arrow(x0, y0, x1, y1, colour=INK):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=1, color=colour))


text(65, 52.5, "Vision Mamba on a microcontroller for colorectal tissue classification", 7.6, weight="bold")

# problem
box(2, 4, 37, 44, ORANGE, "#fef3ec")
text(20.5, 44, "Off-the-shelf Mamba", 7, ORANGE, "bold")
for k in range(6):
    box(5 + 5.6 * k, 32, 3.6, 5, ORANGE, "white")
    if k < 5:
        arrow(8.4 + 5.6 * k, 34.5, 10.9 + 5.6 * k, 34.5, ORANGE)
text(20.5, 26.5, "step-by-step scan unrolls into\nthousands of sequential nodes")
arrow(20.5, 21.5, 20.5, 16.5, ORANGE)
text(20.5, 11, "does not deploy:\ncompiler or quantizer fails", 6.5, ORANGE, "bold")

# method
box(46.5, 4, 37, 44, BLUE, "#eef5fd")
text(65, 44, "MicroPathMamba", 7, BLUE, "bold")
for i in range(6):
    for j in range(6):
        ax.add_patch(plt.Rectangle((58.4 + 2.2 * j, 38.6 - 2.2 * i), 2, 2, fc=BLUE, alpha=0.62 ** abs(i - j), lw=0))
text(65, 22, "same scan written as one\nstatic matrix product\n(proved equal)")
arrow(65, 16.5, 65, 13, BLUE)
text(65, 9, "2.35 M parameters,\n8-bit integers", 6.5, BLUE, "bold")

# result
box(91, 4, 37, 44, GREEN, "#ebf7f4")
text(109.5, 44, "Runs on a real STM32N6", 6.6, GREEN, "bold")
for y, big, small in ((36.5, "96.07%", "test accuracy"), (29.5, "29.07 ms", "per image"), (22.5, "75%", "of steps on the neural\nprocessing unit")):
    text(104.5, y, big, 6.6, INK, "bold", "right")
    text(105.8, y, small, 5.4, GREY, ha="left")
ax.plot([94, 125], [18, 18], color=GREEN, lw=0.6)
text(109.5, 11.3, "No accuracy gain over the same\nnetwork without the Mamba stage\n(95.08% vs 94.96%, 9 runs each)", 5.6)

arrow(39.6, 26, 45.9, 26)
arrow(84.1, 26, 90.4, 26)
fig.savefig(sys.argv[1], metadata={"Author": None, "Creator": None} if sys.argv[1].endswith("pdf") else None, dpi=600)
