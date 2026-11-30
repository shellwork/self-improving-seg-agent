"""Method flowchart: frozen Cellpose-SAM backbone + a coding agent that rewrites only the refinement program.

Pure drawing (no data). Output: figures/fig_pipeline.png
"""
from style import GRID, METHOD_COLOR, SURFACE, TEXT, TEXT_2, save, setup

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE = METHOD_COLOR["D"]
BLUE_BG = "#E3EEFB"
GRAY_BG = "#EEEEE9"


def box(ax, x, y, w, h, title, sub, fill, edge, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.12",
                                facecolor=fill, edgecolor=edge, linewidth=1.6))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=13.5,
            fontweight="bold" if bold else "normal", color=TEXT)
    ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=10.5, color=TEXT_2)


def arrow(ax, p, q, color=TEXT_2, rad=0.0, label=None, lpos=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, color=color, lw=1.6,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text(*lpos, label, ha="center", va="center", fontsize=10.5, color=TEXT_2)


def main():
    setup()
    fig, ax = plt.subplots(figsize=(14.2, 5.6))
    ax.set_xlim(0, 14.2); ax.set_ylim(0, 5.6); ax.axis("off")

    # top row: data path
    box(ax, 0.2, 3.2, 2.3, 1.5, "3D light-sheet\nvolume", "mouse embryo", GRAY_BG, GRID)
    box(ax, 3.1, 3.2, 2.8, 1.5, "Cellpose-SAM", "frozen, run once\n(cellprob, flows, 2D masks)", GRAY_BG, GRID)
    box(ax, 6.5, 3.2, 3.4, 1.5, "refine_segmentation()", "the ONLY editable part\n(Python program)", BLUE_BG, BLUE)
    box(ax, 11.0, 3.2, 2.4, 1.5, "3D nucleus\ninstances", "label volume", GRAY_BG, GRID)
    arrow(ax, (2.5, 3.95), (3.1, 3.95))
    arrow(ax, (5.9, 3.95), (6.5, 3.95))
    arrow(ax, (9.9, 3.95), (11.0, 3.95))

    # bottom row: agent loop
    box(ax, 6.5, 0.35, 3.4, 1.5, "Coding agent", "reads feedback, writes a\nnew program (no code exec)", BLUE_BG, BLUE)
    box(ax, 11.0, 0.35, 3.0, 1.5, "Evaluator (train)", "F1, error types, per-volume\nscores, worst overlays", GRAY_BG, GRID)
    arrow(ax, (12.2, 3.2), (12.4, 1.85), label="score", lpos=(12.85, 2.55))
    arrow(ax, (11.0, 1.1), (9.9, 1.1), color=BLUE, label="feedback\n+ images", lpos=(10.45, 1.55))
    arrow(ax, (8.2, 1.85), (8.2, 3.2), color=BLUE, label="new program", lpos=(9.0, 2.55))

    ax.text(0.2, 1.65, "× 10 rounds", fontsize=13, fontweight="bold", color=BLUE)
    ax.text(0.2, 0.75, "Held-out val picks the final program.\nTest is evaluated once, after freezing.",
            fontsize=11, color=TEXT_2)
    fig.patch.set_facecolor(SURFACE)
    save(fig, "fig_pipeline.png")


if __name__ == "__main__":
    main()
