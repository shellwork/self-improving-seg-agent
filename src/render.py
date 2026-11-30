"""Orthogonal-view overlays for the agent's visual feedback (train split only)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import find_boundaries

from metrics import per_object_status

PRED_COLORS = {"tp": (0.1, 0.9, 0.1), "spurious": (1.0, 0.1, 0.1), "loose": (0.55, 0.45, 1.0),
               "fragment": (1.0, 0.6, 0.0), "merge": (1.0, 0.0, 1.0)}
GT_COLORS = {"tp": (0.2, 0.6, 1.0), "missed": (1.0, 1.0, 0.0), "split": (0.0, 1.0, 1.0),
             "poor_iou": (1.0, 0.5, 0.8), "merged": (1.0, 0.0, 1.0)}


def _norm(img):
    lo, hi = np.percentile(img, [1, 99.7])
    return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)


def _overlay(gray, lab, status, colors):
    rgb = np.stack([gray] * 3, -1)
    b = find_boundaries(lab, mode="inner")
    lut = np.zeros((len(status) + 1, 3))
    for i, s in enumerate(status, start=1):
        lut[i] = colors.get(s, (1, 1, 1))
    col = lut[lab]
    fill = lab > 0
    rgb[fill] = 0.75 * rgb[fill] + 0.25 * col[fill]
    rgb[b] = col[b]
    return rgb


def render(image, gt, pred, spacing, title, out_png):
    gtr, prr, gstat, pstat = per_object_status(gt, pred)
    gray = _norm(image)
    # choose planes through the region with most errors
    bad = np.isin(prr, np.nonzero(pstat != "tp")[0] + 1) | np.isin(gtr, np.nonzero(gstat != "tp")[0] + 1)
    focus = bad if bad.any() else (gtr > 0)
    if not focus.any():
        focus = np.ones_like(gtr, bool)
    z = int(np.argmax(focus.sum((1, 2))))
    y = int(np.argmax(focus.sum((0, 2))))
    x = int(np.argmax(focus.sum((0, 1))))
    zr = spacing[0] / spacing[1]
    views = [("XY z=%d" % z, np.s_[z, :, :], 1.0), ("XZ y=%d" % y, np.s_[:, y, :], zr), ("YZ x=%d" % x, np.s_[:, :, x], zr)]
    fig, axes = plt.subplots(3, 2, figsize=(11, 13), gridspec_kw=dict(height_ratios=[2.2, 1, 1]))
    for r, (name, sl, asp) in enumerate(views):
        axes[r, 0].imshow(_overlay(gray[sl], prr[sl], pstat, PRED_COLORS), aspect=asp, interpolation="nearest")
        axes[r, 0].set_title(f"PRED {name}", fontsize=9)
        axes[r, 1].imshow(_overlay(gray[sl], gtr[sl], gstat, GT_COLORS), aspect=asp, interpolation="nearest")
        axes[r, 1].set_title(f"GT {name}", fontsize=9)
        for a in axes[r]:
            a.axis("off")
    leg = ("PRED: green=matched, red=spurious(background), purple=loose(right nucleus but IoU<0.5, e.g. too large),\n"
           "orange=fragment(piece inside a nucleus), magenta=merge(>=2 nuclei)\n"
           "GT: blue=matched, yellow=missed, cyan=over-split, pink=poor IoU, magenta=merged")
    fig.suptitle(title + "\n" + leg, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=70)
    plt.close(fig)
