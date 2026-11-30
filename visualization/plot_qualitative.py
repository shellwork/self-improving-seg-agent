"""Qualitative figures on one held-out test volume (default F41_056).

  fig_qualitative_<VOL>.png : GT | A raw Cellpose-SAM | C one-shot | D iterative   (XY and XZ views)
  fig_problem_<VOL>.png     : GT | A only, with arrows naming the two failure modes

Re-runs the frozen programs (programs/frozen/*_s0.py) in the project's sandbox. Allowed for test volumes only
after the final run (results/final_test.lock exists); nothing in results/ changes. Predictions are cached.

  conda activate cellagent
  python plot_qualitative.py [VOLUME] [SPLIT]

Outlines: blue = predicted nucleus matched to GT (IoU >= 0.5), orange = error, aqua = ground truth.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import seg_utils as su
from style import METHOD_SHORT, SURFACE, TEXT, TEXT_2, save, setup

SHOW = ["A", "C", "D"]


def main(volume="F41_056", split="test"):
    setup()
    import metrics
    image, _, spacing, gt = su.load(split, volume)
    gray = su.norm(image)
    z, y = su.best_planes(gt)
    zs, ys, xs = su.crop_box(gt)
    zr = spacing[0] / spacing[1]

    cols = [("Ground truth", gt, None, None)]
    for m in SHOW:
        pred = su.run_program(su.frozen(m), split, volume, m)
        prr, good = su.status_ids(gt, pred)
        f1 = metrics.evaluate(gt, pred)["f1@0.5"]
        cols.append((f"{METHOD_SHORT[m].split(': ')[1]}\nF1 = {f1:.2f}", prr, good, m))

    h_xy, h_xz, w = ys.stop - ys.start, (zs.stop - zs.start) * zr, xs.stop - xs.start

    def draw(panels, name, width, notes=None):
        n = len(panels)
        fig, axes = plt.subplots(2, n, figsize=(width, width * (h_xy + h_xz) / (n * w) + 0.9), squeeze=False,
                                 gridspec_kw=dict(height_ratios=[h_xy, h_xz], hspace=0.03, wspace=0.03))
        for c, (title, lab, good, m) in enumerate(panels):
            axes[0, c].imshow(su.outline(gray[z][ys, xs], lab[z][ys, xs], good), interpolation="nearest")
            axes[1, c].imshow(su.outline(gray[zs, y, xs], lab[zs, y, xs], good, thick=False), aspect=zr,
                              interpolation="nearest")
            axes[0, c].set_title(title, fontsize=15, loc="center", color=TEXT,
                                 fontweight="bold" if m == "D" else "normal")
            for a in axes[:, c]:
                a.set_xticks([]); a.set_yticks([])
                for sp in a.spines.values():
                    sp.set_visible(False)
        axes[0, 0].set_ylabel("top view (XY)", fontsize=12, color=TEXT_2)
        axes[1, 0].set_ylabel("side view (XZ)", fontsize=12, color=TEXT_2)
        if notes:
            notes(axes)
        handles = [Line2D([], [], color=su.GT_COL, lw=4, label="ground truth"),
                   Line2D([], [], color=su.OK, lw=4, label="correct nucleus"),
                   Line2D([], [], color=su.BAD, lw=4, label="error")]
        if n == 2:
            handles = [handles[0], handles[2]]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=12, bbox_to_anchor=(0.5, 0.0))
        fig.patch.set_facecolor(SURFACE)
        save(fig, name)

    def problem_notes(axes):
        box = dict(boxstyle="round,pad=0.3", fc=SURFACE, ec="none", alpha=0.92)
        axes[0, 1].annotate("too large", xy=(0.17, 0.60), xycoords="axes fraction", xytext=(0.03, 0.93),
                            fontsize=14, fontweight="bold", color=TEXT, bbox=box,
                            arrowprops=dict(arrowstyle="-|>", color=SURFACE, lw=2))
        axes[1, 1].annotate("broken into\nslabs in z", xy=(0.17, 0.70), xycoords="axes fraction",
                            xytext=(0.02, 0.97), va="top", fontsize=14, fontweight="bold", color=TEXT, bbox=box,
                            arrowprops=dict(arrowstyle="-|>", color=SURFACE, lw=2))

    draw(cols, f"fig_qualitative_{volume}.png", 15)
    draw([cols[0], ("Cellpose-SAM (raw)", cols[1][1], cols[1][2], "A")], f"fig_problem_{volume}.png", 7.5,
         notes=problem_notes)


if __name__ == "__main__":
    main(*sys.argv[1:])
