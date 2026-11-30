"""One real round of the agent loop (run D_s0, round 1 -> round 2, train volume F33_071).

Left: the overlay of program_001 on F33_071, which the agent opened before writing program_002.
Middle: the agent's diagnosis and fix, quoted from the docstring of program_002.py.
Right: program_002 on the same volume.
Output: figures/fig_agent_round.png
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import seg_utils as su
from style import METHOD_COLOR, ROOT, SURFACE, TEXT, TEXT_2, save, setup

VOL, R0, R1 = "F33_071", 1, 2


def main():
    setup()
    import metrics
    image, _, spacing, gt = su.load("train", VOL)
    gray = su.norm(image)
    z, y = su.best_planes(gt)
    zs, ys, xs = su.crop_box(gt, pad=20)
    zr = spacing[0] / spacing[1]
    panels = []
    for k in (R0, R1):
        pred = su.run_program(ROOT / "runs" / "D_s0" / "workspace" / f"program_{k:03d}.py", "train", VOL, f"D_s0_r{k}")
        prr, good = su.status_ids(gt, pred)
        panels.append((k, prr, good, metrics.evaluate(gt, pred)["f1@0.5"]))

    h_xy, h_xz, w = ys.stop - ys.start, (zs.stop - zs.start) * zr, xs.stop - xs.start
    fig = plt.figure(figsize=(14, 14 * (h_xy + h_xz) / (2.9 * w) + 0.8))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 0.9, 1], height_ratios=[h_xy, h_xz], wspace=0.04, hspace=0.03)
    for col, (k, lab, good, f1) in zip((0, 2), panels):
        a1, a2 = fig.add_subplot(gs[0, col]), fig.add_subplot(gs[1, col])
        a1.imshow(su.outline(gray[z][ys, xs], lab[z][ys, xs], good), interpolation="nearest")
        a2.imshow(su.outline(gray[zs, y, xs], lab[zs, y, xs], good, thick=False), aspect=zr, interpolation="nearest")
        a1.set_title(f"Round {k}   F1 = {f1:.2f}", fontsize=17, loc="center", color=TEXT,
                     fontweight="bold" if k == R1 else "normal")
        for a in (a1, a2):
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)

    mid = fig.add_subplot(gs[:, 1]); mid.axis("off"); mid.set_xlim(0, 1); mid.set_ylim(0, 1)
    blue = METHOD_COLOR["D"]
    mid.add_patch(FancyBboxPatch((0.04, 0.60), 0.92, 0.2, boxstyle="round,pad=0.02,rounding_size=0.04",
                                 fc="#FDEBDF", ec=METHOD_COLOR["C"], lw=1.5))
    mid.text(0.5, 0.765, "agent sees", ha="center", va="center", fontsize=13, color=TEXT_2)
    mid.text(0.5, 0.68, "“objects are too loose\n(halo around bright nuclei)”", ha="center", va="center",
             fontsize=14.5, color=TEXT, linespacing=1.4)
    mid.add_patch(FancyArrowPatch((0.5, 0.585), (0.5, 0.465), arrowstyle="-|>", mutation_scale=22, color=TEXT_2, lw=2))
    mid.add_patch(FancyBboxPatch((0.04, 0.20), 0.92, 0.24, boxstyle="round,pad=0.02,rounding_size=0.04",
                                 fc="#E3EEFB", ec=blue, lw=1.5))
    mid.text(0.5, 0.405, "agent writes", ha="center", va="center", fontsize=13, color=TEXT_2)
    mid.text(0.5, 0.30, "“tighten each object\nindividually by its own\nhalf-maximum intensity”", ha="center",
             va="center", fontsize=14.5, color=TEXT, linespacing=1.4)
    fig.patch.set_facecolor(SURFACE)
    save(fig, "fig_agent_round.png")


if __name__ == "__main__":
    main()
