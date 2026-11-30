"""Helpers shared by the image figures: load a volume, run a program through the sandboxed evaluator
(cached), and draw outlines / instance fills on a grayscale slice."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from style import ROOT

sys.path.insert(0, str(ROOT / "src"))

CACHE = Path(__file__).resolve().parent / "cache"
OK = np.array([0x25, 0x7D, 0xE0]) / 255      # blue: matched nucleus
BAD = np.array([0xF4, 0x72, 0x30]) / 255     # orange: error
GT_COL = np.array([0x00, 0xB8, 0x94]) / 255  # aqua: ground truth
# decorative instance colors (identity carries no meaning here)
INST = np.array([[0x25, 0x7D, 0xE0], [0xF4, 0x72, 0x30], [0x00, 0xB8, 0x94], [0xF2, 0xA6, 0x00],
                 [0xEE, 0x7F, 0xAC], [0x6A, 0x4C, 0xE2], [0x00, 0x8A, 0x17], [0xEC, 0x46, 0x47]]) / 255


def load(split: str, volume: str):
    from evaluator import load_volume
    return load_volume(split, volume)  # image, cache, spacing, gt


def run_program(prog: Path, split: str, volume: str, tag: str) -> np.ndarray:
    """Run one program on one volume in the project's sandbox; cache the labels in visualization/cache/."""
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{split}_{volume}_{tag}.npz"
    if f.exists():
        return np.load(f)["pred"]
    import protocol
    from evaluator import run_one
    if split in protocol.TEST_SPLITS and not protocol.FINAL_LOCK.exists():
        raise SystemExit("test volumes can be inspected only after the final run")
    status, pred, dt = run_one(str(prog), None, split, volume)
    if status != "ok":
        raise SystemExit(f"{tag}: {pred}")
    print(f"{tag} on {volume}: {dt:.1f} s CPU")
    np.savez_compressed(f, pred=pred.astype(np.int32))
    return pred


def frozen(method: str) -> Path:
    return ROOT / "programs" / "frozen" / f"{method}_s0.py"


def norm(img, hi_pct=99.95):
    lo, hi = np.percentile(img, [1, hi_pct])
    return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)


def status_ids(gt, pred):
    """Ids of predicted objects that are matched at IoU >= 0.5, and the relabelled prediction."""
    import metrics
    _, prr, _, pstat = metrics.per_object_status(gt, pred)
    return prr, np.nonzero(pstat == "tp")[0] + 1


def outline(gray, lab, good_ids=None, thick=True, color=None):
    """Outline each object; blue if its id is in good_ids, orange otherwise (aqua / `color` when good_ids is None)."""
    from scipy import ndimage
    from skimage.segmentation import find_boundaries
    rgb = np.stack([gray] * 3, -1)
    b = find_boundaries(lab, mode="inner")
    if thick:
        b = ndimage.binary_dilation(b)
    owner = np.where(lab > 0, lab, ndimage.grey_dilation(lab, size=3))
    b &= owner > 0
    if good_ids is None:
        rgb[b] = GT_COL if color is None else color
    else:
        good = np.isin(owner, good_ids)
        rgb[b & good] = OK
        rgb[b & ~good] = BAD
    return rgb


def instances(gray, lab, alpha=0.55):
    """Fill each object with a decorative color (for 'this is the 3D instance output' thumbnails)."""
    rgb = np.stack([gray] * 3, -1)
    m = lab > 0
    col = INST[(lab[m] - 1) % len(INST)]
    rgb[m] = (1 - alpha) * rgb[m] + alpha * col
    return rgb


def crop_box(gt, pad=25):
    zz, yy, xx = np.nonzero(gt)
    return (slice(max(zz.min() - 3, 0), zz.max() + 4),
            slice(max(yy.min() - pad, 0), yy.max() + pad),
            slice(max(xx.min() - pad, 0), xx.max() + pad))


def best_planes(gt):
    return int(np.argmax((gt > 0).sum((1, 2)))), int(np.argmax((gt > 0).sum((0, 2))))
