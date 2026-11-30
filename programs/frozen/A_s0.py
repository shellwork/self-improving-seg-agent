"""Method A: Cellpose-SAM 2.5D output (per-plane + Cellpose stitch3D, thr 0.5), no extra post-processing."""
import numpy as np

PARAMS = {}


def refine_segmentation(image, cache, spacing):
    return cache["masks_init"].astype(np.int32)
