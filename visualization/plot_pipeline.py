"""Method flowchart with real thumbnails (train volume F33_071).

Top row:  3D volume -> Cellpose-SAM (frozen) -> cell probability -> refine() (agent's code) -> 3D nuclei
Loop:     3D nuclei -> errors on train -> coding agent -> new code -> refine()
All arrows are horizontal or vertical. Output: figures/fig_pipeline.png
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import seg_utils as su
from style import GRID, METHOD_COLOR, SURFACE, TEXT, TEXT_2, save, setup

BLUE = METHOD_COLOR["D"]
BLUE_BG = "#E3EEFB"
GRAY_BG = "#EEEEE9"
VOL = "F33_071"


def thumbs():
    image, cache, _, gt = su.load("train", VOL)
    z, _ = su.best_planes(gt)
    _, ys, xs = su.crop_box(gt, pad=15)
    side = max(ys.stop - ys.start, xs.stop - xs.start)
    y0 = max((ys.start + ys.stop) // 2 - side // 2, 0)
    x0 = max((xs.start + xs.stop) // 2 - side // 2, 0)
    sl = np.s_[y0:y0 + side, x0:x0 + side]
    gray = su.norm(image[z])
    cp = plt.get_cmap("magma")(np.clip((cache["cellprob"][z][sl] + 6) / 12, 0, 1))[..., :3]
    out = su.run_program(su.frozen("D"), "train", VOL, "D")
    a = su.run_program(su.frozen("A"), "train", VOL, "A")
    prr, good = su.status_ids(gt, a)
    return np.stack([gray[sl]] * 3, -1), cp, su.instances(gray, out[z])[sl], su.outline(gray, prr[z], good)[sl]


def box(ax, x, y, w, h, title, sub, fill, edge, mono=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.15",
                                facecolor=fill, edgecolor=edge, linewidth=2))
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=16, fontweight="bold",
            color=TEXT, family="DejaVu Sans Mono" if mono else None)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=13, color=TEXT_2)


def thumb(ax, img, x, y, s, label, above=True):
    ax.imshow(img, extent=[x, x + s, y, y + s], interpolation="nearest", zorder=2)
    ax.add_patch(plt.Rectangle((x, y), s, s, fill=False, edgecolor=GRID, lw=1.5, zorder=3))
    ax.text(x + s / 2, y + s + 0.15 if above else y - 0.15, label, ha="center", va="bottom" if above else "top",
            fontsize=14, color=TEXT)


def arrow(ax, p, q, color=TEXT_2, label=None, lpos=None, ha="center"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=20, color=color, lw=2.2, zorder=4))
    if label:
        ax.text(*lpos, label, ha=ha, va="center", fontsize=13, color=color)


def main():
    setup()
    raw, cp, inst, err = thumbs()
    fig, ax = plt.subplots(figsize=(15, 7.4))
    ax.set_xlim(0, 14.8); ax.set_ylim(0, 7.3); ax.set_aspect("equal"); ax.axis("off")
    S, TY, BY = 2.2, 4.4, 0.6          # thumbnail size, top-row y, bottom-row y
    MID, BMID = TY + S / 2, BY + S / 2

    thumb(ax, raw, 0.2, TY, S, "3D volume")
    arrow(ax, (2.45, MID), (3.05, MID))
    box(ax, 3.05, MID - 0.65, 2.4, 1.3, "Cellpose-SAM", "frozen", GRAY_BG, GRID)
    arrow(ax, (5.5, MID), (6.1, MID))
    thumb(ax, cp, 6.1, TY, S, "cell probability")
    arrow(ax, (8.35, MID), (8.95, MID))
    box(ax, 8.95, MID - 0.65, 3.0, 1.3, "refine()", "code written by agent", BLUE_BG, BLUE, mono=True)
    arrow(ax, (12.0, MID), (12.5, MID))
    thumb(ax, inst, 12.5, TY, S, "3D nuclei")

    thumb(ax, err, 12.5, BY, S, "errors on train", above=False)
    arrow(ax, (13.6, TY - 0.05), (13.6, BY + S + 0.05), label="evaluate", lpos=(13.75, (TY + BY + S) / 2), ha="left")
    box(ax, 8.95, BMID - 0.65, 3.0, 1.3, "Coding agent", "looks at the images", BLUE_BG, BLUE)
    arrow(ax, (12.45, BMID), (12.0, BMID), color=BLUE)
    arrow(ax, (10.45, BMID + 0.7), (10.45, MID - 0.7), color=BLUE, label="new code",
          lpos=(10.6, (TY + BY + S) / 2), ha="left")
    ax.text(7.25, BMID, "↻  10 rounds", ha="center", va="center", fontsize=22, fontweight="bold", color=BLUE)
    fig.patch.set_facecolor(SURFACE)
    save(fig, "fig_pipeline.png")


if __name__ == "__main__":
    main()
