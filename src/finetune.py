"""Method E: fine-tune Cellpose-SAM on N annotated volumes (2D XY slices), then cache its outputs.

Training volumes come from the 'ft' split (embryos disjoint from val/test).
After training, backbone.run() is called with the fine-tuned weights under cache tag 'ft_N{N}_s{seed}',
so the same evaluator / programs can be applied (method E = fine-tuned backbone + identity program).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True, help="number of annotated training volumes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--eval_splits", nargs="+", default=["val", "test", "test_low"])
    a = ap.parse_args()
    from cellpose import models, train
    tag = f"ft_N{a.n}_s{a.seed}"
    import protocol
    names = protocol.split_names("ft")
    rng = random.Random(a.seed)
    names = rng.sample(names, a.n)
    imgs, labs = [], []
    for n in names:
        v = np.load(ROOT / "data" / "vols" / "ft" / f"{n}.npz")
        # normalise with volume-level percentiles, matching inference (Cellpose norm3D=True, 1-99 pct)
        vol = v["image"].astype(np.float32)
        lo, hi = np.percentile(vol, [1, 99])
        vol = (vol - lo) / max(hi - lo, 1e-6)
        for z in range(vol.shape[0]):  # include empty planes as negatives
            imgs.append(vol[z]); labs.append(v["gt"][z].astype(np.int32))
    print(f"{tag}: {len(names)} volumes -> {len(imgs)} XY slices (incl. empty)", flush=True)
    dev = torch.device(f"cuda:{a.gpu}")
    model = models.CellposeModel(gpu=True, device=dev, pretrained_model="cpsam")
    save_dir = Path("/mnt/data/users/xiaolong/16824_blastospim/models")
    save_dir.mkdir(parents=True, exist_ok=True)
    nimg = max(len(imgs), 64)
    path, tr_loss, _ = train.train_seg(model.net, train_data=imgs, train_labels=labs, batch_size=a.batch,
                                       learning_rate=1e-5, weight_decay=0.1, n_epochs=a.epochs,
                                       nimg_per_epoch=min(nimg, 200), min_train_masks=0, normalize=False,
                                       save_path=str(save_dir), model_name=tag)
    meta = {"tag": tag, "train_volumes": names, "n_slices": len(imgs), "epochs": a.epochs,
            "final_loss": float(tr_loss[-1]) if len(tr_loss) else None, "model_path": str(path)}
    (save_dir / f"{tag}.json").write_text(json.dumps(meta, indent=1))
    del model; torch.cuda.empty_cache()
    from backbone import run
    big = Path("/mnt/data/users/xiaolong/16824_blastospim/cache") / tag
    big.mkdir(parents=True, exist_ok=True)
    link = ROOT / "data" / "cache" / tag
    if not link.exists():
        link.symlink_to(big)
    for s in a.eval_splits:
        run(s, gpu=a.gpu, model_path=str(path), tag=tag)


if __name__ == "__main__":
    main()
