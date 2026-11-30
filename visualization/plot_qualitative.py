"""Qualitative comparison on one held-out test volume: GT vs. A (raw Cellpose-SAM), C (one-shot), D (iterative).

Re-runs the frozen programs (programs/frozen/*_s0.py) through the project's sandboxed evaluator on one
test volume. This is allowed by the protocol only after the final run (results/final_test.lock exists);
it changes nothing in results/. Predictions are cached in visualization/cache/ so re-plotting is instant.

  conda activate cellagent
  python plot_qualitative.py                 # default volume F41_056
  python plot_qualitative.py F42_063 test    # any test / test_low volume

Colors: predicted nucleus outlines are blue when matched to a GT nucleus (IoU >= 0.5) and orange when wrong
(spurious, fragment, too large, merge). GT outlines are drawn in light gray.
Output: figures/fig_qualitative_<volume>.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from style import FIG_DIR, METHOD_SHORT, ROOT, SURFACE, TEXT, save, setup

sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

CACHE = Path(__file__).resolve().parent / "cache"
SHOW = ["A", "C", "D"]
OK = np.array([0x25, 0x7D, 0xE0]) / 255     # blue: matched
BAD = np.array([0xF4, 0x72, 0x30]) / 255    # orange: error
GT_COL = np.array([0x00, 0xB8, 0x94]) / 255   # aqua: GT outline


def predict(method: str, split: str, volume: str) -> np.ndarray:
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{split}_{volume}_{method}.npz"
    if f.exists():
        return np.load(f)["pred"]
    import protocol
    from evaluator import run_one
    if split in protocol.TEST_SPLITS and not protocol.FINAL_LOCK.exists():
        raise SystemExit("test volumes can be inspected only after the final run")
    prog = ROOT / "programs" / "frozen" / f"{method}_s0.py"
    status, pred, dt = run_one(str(prog), None, split, volume)
    if status != "ok":
        raise SystemExit(f"{method}: {pred}")
    print(f"{method}: ran in {dt:.1f} s CPU")
    np.savez_compressed(f, pred=pred.astype(np.int32))
    return pred


def norm(img):
    lo, hi = np.percentile(img, [1, 99.95])
    return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)


def outline(gray, lab, good_ids=None, thick=True):
    """Outline each object with a 2-px line (inner boundary grown by one pixel), colored by the object's status."""
    from scipy import ndimage
    rgb = np.stack([gray] * 3, -1)
    b = find_boundaries(lab, mode="inner")
    if thick:  # XY view; the XZ view is stretched ~5x in z, where a 1-px line is already thick
        b = ndimage.binary_dilation(b)
    owner = np.where(lab > 0, lab, ndimage.grey_dilation(lab, size=3))  # label that owns each outline pixel
    b &= owner > 0
    if good_ids is None:
        rgb[b] = GT_COL
    else:
        good = np.isin(owner, good_ids)
        rgb[b & good] = OK
        rgb[b & ~good] = BAD
    return rgb


def main(volume="F41_056", split="test"):
    setup()
    import metrics
    from evaluator import load_volume
    image, _, spacing, gt = load_volume(split, volume)
    preds = {m: predict(m, split, volume) for m in SHOW}
    gray = norm(image)
    z = int(np.argmax((gt > 0).sum((1, 2))))
    y = int(np.argmax((gt > 0).sum((0, 2))))
    zr = spacing[0] / spacing[1]

    cols = [("Ground truth", gt, None, None)]
    for m in SHOW:
        gtr, prr, gstat, pstat = metrics.per_object_status(gt, preds[m])
        good = np.nonzero(pstat == "tp")[0] + 1
        f1 = metrics.evaluate(gt, preds[m])["f1@0.5"]
        cols.append((f"{METHOD_SHORT[m]}\nF1@0.5 = {f1:.2f}", prr, good, m))

    # crop to the embryo (bounding box of GT, padded)
    zz, yy, xx = np.nonzero(gt)
    pad = 25
    ys = slice(max(yy.min() - pad, 0), yy.max() + pad)
    xs = slice(max(xx.min() - pad, 0), xx.max() + pad)

    zs = slice(max(zz.min() - 3, 0), zz.max() + 4)
    h_xy = ys.stop - ys.start
    h_xz = (zs.stop - zs.start) * zr
    w = xs.stop - xs.start

    def draw(panels, name, caption, width):
        n = len(panels)
        fig, axes = plt.subplots(2, n, figsize=(width, width * (h_xy + h_xz) / (n * w) + 1.2), squeeze=False,
                                 gridspec_kw=dict(height_ratios=[h_xy, h_xz], hspace=0.04, wspace=0.03))
        for c, (title, lab, good, m) in enumerate(panels):
            axes[0, c].imshow(outline(gray[z][ys, xs], lab[z][ys, xs], good), interpolation="nearest")
            axes[1, c].imshow(outline(gray[zs, y, xs], lab[zs, y, xs], good, thick=False), aspect=zr,
                              interpolation="nearest")
            axes[0, c].set_title(title, fontsize=14, loc="center", color=TEXT,
                                 fontweight="bold" if m == "D" else "normal")
            for a in axes[:, c]:
                a.set_xticks([]); a.set_yticks([])
                for sp in a.spines.values():
                    sp.set_visible(False)
        axes[0, 0].set_ylabel(f"XY  (z = {z})", fontsize=12)
        axes[1, 0].set_ylabel("XZ  (z stretched to µm)", fontsize=12)
        fig.text(0.125, 0.02, caption, fontsize=11, color=TEXT)
        fig.patch.set_facecolor(SURFACE)
        save(fig, name)

    draw(cols, f"fig_qualitative_{volume}.png",
         f"Held-out test volume {volume}.   Outlines: blue = matched nucleus (IoU ≥ 0.5),  "
         "orange = error (background FP, fragment, too large, merge);  aqua = ground truth.", 15)
    # problem slide: ground truth vs. the raw foundation-model output only
    draw(cols[:2], f"fig_problem_{volume}.png",
         "aqua = ground truth;  orange = Cellpose-SAM errors\n(too large, fragmented in z, merged)", 7.5)

if __name__ == "__main__":
    main(*sys.argv[1:])
