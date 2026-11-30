"""Headroom check: Cellpose-SAM 2.5D baseline metrics + oracle upper bounds per operation.

Uses annotations, so by protocol run it on train / val only (test only for a post-hoc analysis after the final run).
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import metrics
from evaluator import list_split, load_volume

ROOT = Path(__file__).resolve().parents[1]


def one(args):
    split, name, tag = args
    _, cache, _, gt = load_volume(split, name, tag)
    r = metrics.evaluate(gt, cache["masks_init"])
    r.update(metrics.oracle_bounds(gt, cache["masks_init"]))
    r["name"] = name
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--tag", default="cpsam")
    a = ap.parse_args()
    out = {}
    for s in a.splits:
        names = list_split(s)
        with ProcessPoolExecutor(8) as ex:
            recs = list(ex.map(one, [(s, n, a.tag) for n in names]))
        keys = ["f1@0.5", "f1@0.75", "f1@0.5:0.95", "precision", "recall", "mean_matched_iou", "oracle_filter", "oracle_merge", "oracle_split", "oracle_shrink", "oracle_all"]
        summ = {k: float(np.mean([r[k] for r in recs])) for k in keys}
        for k in ["err_spurious", "err_loose", "err_fragment", "err_merge_pred", "err_split_gt", "err_poor_iou_gt", "err_missed", "n_gt", "n_pred"]:
            summ[k] = int(sum(r[k] for r in recs))
        summ["n_volumes"] = len(recs)
        out[s] = {"summary": summ, "per_volume": recs}
        print(s, json.dumps(summ), flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"headroom_{a.tag}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
