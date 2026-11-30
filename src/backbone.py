"""Run the frozen Cellpose-SAM backbone once per volume and cache its outputs.

For every volume we cache (at the downsampled XY resolution):
  cellprob  (Z,Y,X) float16  - per-plane cell probability logits
  dP        (2,Z,Y,X) float16 - per-plane XY flow fields
  masks2d   (Z,Y,X) uint16   - per-plane 2D instance masks (independent ids per plane)
  masks_init(Z,Y,X) uint32   - Cellpose's own 2.5D result (stitch3D, default thr) = method A

The backbone and its settings are fixed here and never touched by the agent.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BACKBONE = dict(model="cpsam", flow_threshold=0.4, cellprob_threshold=0.0,
                stitch_threshold=0.5, min_size=15, batch_size=32, normalize=True)


def run(split: str, names=None, gpu: int = 0, model_path: str | None = None, tag: str = "cpsam"):
    from cellpose import models, utils
    dev = torch.device(f"cuda:{gpu}")
    model = models.CellposeModel(gpu=True, device=dev, pretrained_model=model_path or "cpsam")
    vol_dir = ROOT / "data" / "vols" / split
    out_dir = ROOT / "data" / "cache" / tag / split
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(vol_dir.glob("*.npz"))
    if names:
        files = [f for f in files if f.stem in names]
    for f in files:
        dst = out_dir / f"{f.stem}.npz"
        if dst.exists():
            continue
        img = np.load(f)["image"]
        t0 = time.time()
        masks_init, flows, _ = model.eval(img, z_axis=0, channel_axis=None, do_3D=False,
                                          stitch_threshold=BACKBONE["stitch_threshold"],
                                          flow_threshold=BACKBONE["flow_threshold"],
                                          cellprob_threshold=BACKBONE["cellprob_threshold"],
                                          min_size=BACKBONE["min_size"],
                                          batch_size=BACKBONE["batch_size"])
        dP, cellprob = flows[1], flows[2]
        t_net = time.time() - t0
        # per-plane masks without stitching (recomputed from the same flows)
        masks2d = model._compute_masks(img.shape + (1,), dP, cellprob,
                                       flow_threshold=BACKBONE["flow_threshold"],
                                       cellprob_threshold=BACKBONE["cellprob_threshold"],
                                       min_size=BACKBONE["min_size"], stitch_threshold=0.0, niter=200)
        np.savez_compressed(dst, cellprob=cellprob.astype(np.float16), dP=dP.astype(np.float16),
                            masks2d=masks2d.astype(np.uint16), masks_init=masks_init.astype(np.uint32))
        print(f"{split}/{f.stem}: {time.time()-t0:.1f}s (net+masks {t_net:.1f}s) "
              f"n_init={len(np.unique(masks_init))-1}", flush=True)
    (out_dir / "backbone_config.json").write_text(json.dumps({**BACKBONE, "model_path": model_path or "cpsam"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--names", nargs="*")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model_path", default=None)
    ap.add_argument("--tag", default="cpsam")
    a = ap.parse_args()
    run(a.split, a.names, a.gpu, a.model_path, a.tag)
