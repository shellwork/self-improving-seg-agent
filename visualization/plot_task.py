"""'What is the task': three training embryos at increasing developmental stage, ground-truth nuclei filled.

Max-intensity projection along z; each GT nucleus gets a (decorative) color. Shows that the job is to find
every nucleus as a separate 3D object, and that the count grows quickly with development.
Output: figures/fig_task.png
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

import seg_utils as su
from style import SURFACE, TEXT, TEXT_2, save, setup

VOLUMES = ["H3_003", "M7_003", "F40_137"]   # train split: 8, 16 and 61 nuclei


def main():
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.9), gridspec_kw=dict(wspace=0.06))
    for a, v in zip(axes, VOLUMES):
        image, _, _, gt = su.load("train", v)
        _, ys, xs = su.crop_box(gt, pad=20)
        side = max(ys.stop - ys.start, xs.stop - xs.start)           # square crop
        cy, cx = (ys.start + ys.stop) // 2, (xs.start + xs.stop) // 2
        y0, x0 = max(cy - side // 2, 0), max(cx - side // 2, 0)
        mip = su.norm(image.max(0), 99.9)[y0:y0 + side, x0:x0 + side]
        lab = gt.max(0)[y0:y0 + side, x0:x0 + side]
        a.imshow(su.instances(mip, lab, alpha=0.5), interpolation="nearest")
        n = len(np.unique(gt)) - 1
        a.set_title(f"{n} nuclei", fontsize=18, loc="center", color=TEXT, fontweight="bold")
        a.axis("off")
    fig.add_artist(FancyArrowPatch((0.15, 0.08), (0.88, 0.08), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=22, color=TEXT_2, lw=2))
    fig.text(0.5, 0.05, "embryo development", ha="center", va="top", fontsize=14, color=TEXT_2)
    fig.patch.set_facecolor(SURFACE)
    save(fig, "fig_task.png")


if __name__ == "__main__":
    main()
