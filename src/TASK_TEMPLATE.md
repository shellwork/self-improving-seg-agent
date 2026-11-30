# Task: improve a 3D nucleus instance-segmentation program

You are improving a Python post-processing program for 3D nucleus instance segmentation of
light-sheet images of preimplantation mouse embryos (BlastoSPIM dataset, 8- to 64-cell stage).

A frozen deep network (Cellpose-SAM) was run **plane by plane** on each 3D volume. Its outputs are cached.
Your program turns those cached outputs into a final 3D instance-label volume. The network is never retrained.

## The function you write

```python
def refine_segmentation(image, cache, spacing) -> np.ndarray:
    # image   : (Z, Y, X) uint16 raw intensities
    # cache   : dict of numpy arrays, all (Z, Y, X) unless noted
    #   'cellprob'   float32  per-plane cell-probability logits (>0 means "inside a nucleus")
    #   'dP'         float32  (2, Z, Y, X) per-plane XY flow field (dy, dx) pointing to nucleus centres
    #   'masks2d'    int32    per-plane 2D instance masks (ids are independent in each plane)
    #   'masks_init' int32    Cellpose's own 3D result: masks2d stitched across z (IoU>0.5 linking)
    # spacing : (dz, dy, dx) in microns, approximately (2.0, 0.416, 0.416) -> strongly anisotropic
    # return  : (Z, Y, X) integer label volume, 0 = background, one id per nucleus
```

Rules (enforced by the evaluator; violations make the candidate fail):
- Allowed imports: numpy, scipy, skimage, math, collections, itertools, functools, heapq, typing, dataclasses, warnings.
- No file or network access, no `open`, `eval`, `exec`, `getattr`, no saving/loading arrays, no `from x import *`,
  no attribute whose name starts with `_` (e.g. `np._core`, `obj._x`), no reaching other modules through attributes
  (e.g. `warnings.sys`). Programs run in an OS sandbox with no file-system or network access.
- Must return an integer array with exactly the input shape. Max 180 s of CPU time per volume, single-threaded
  (volumes are up to ~100 x 800 x 550 voxels, 4-64 nuclei). A candidate that exceeds it on any volume is invalid.
- Keep a module-level `PARAMS = {...}` dict with your tunable constants.
- You cannot run code yourself. Each file you submit is executed by a fixed evaluator; you get back scores and overlay images.

## Scoring

Primary metric: mean per-volume F1 at 3D IoU > 0.5 with one-to-one matching (higher is better).
Also reported: F1@0.75/0.9, mean matched IoU, cell-count error, and an error taxonomy:
- predicted-object side:
  - `spurious` : unmatched object lying mostly in background (false positive)
  - `loose`    : unmatched object that contains > 50% of exactly one true nucleus, but IoU <= 0.5
                 (right nucleus, wrong boundary - typically too large, or extended along z)
  - `fragment` : unmatched object lying mostly inside a true nucleus (piece of an over-split nucleus)
  - `merge`    : object containing > 50% of two or more true nuclei
- ground-truth side:
  - `split`    : true nucleus containing >= 50% of two or more predicted objects
  - `poor_iou` : true nucleus mostly covered by one prediction but with IoU <= 0.5
  - `missed`   : true nucleus not explained by the above

Your program is selected and finally tested on **other embryos** than the ones you get feedback on,
so prefer robust, general rules over rules tuned to individual volumes.

## Files in this directory
- `program_XXX.py` : all previous candidates (`program_000.py` is the starting point).
- `history.md`     : scores of all previous candidates on the development volumes.
- `feedback_XXX.md`: detailed per-volume results of candidate XXX.
- `overlays_XXX/*.png`: orthogonal views (XY, XZ, YZ) of the worst development volumes for candidate XXX.
  Left column = prediction coloured by error type, right column = ground truth coloured by outcome.
  Z is stretched in XZ/YZ views to physical aspect.
