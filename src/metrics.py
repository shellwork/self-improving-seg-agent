"""Fixed 3D instance-segmentation evaluator.

All functions take integer label volumes (0 = background) of identical shape.
Matching at IoU > 0.5 is guaranteed one-to-one, so no Hungarian step is needed
for thresholds >= 0.5.
"""
from __future__ import annotations

import numpy as np

IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))  # 0.5, 0.55, ..., 0.95


def relabel_sequential(lab: np.ndarray) -> np.ndarray:
    """Map the ids present in `lab` to 1..n in increasing order (0 stays background).

    Linear time via a lookup table (np.unique sorts, which takes ~15 s on a 40M-voxel volume).
    Falls back to np.unique for huge or negative ids."""
    flat = lab.ravel()
    mx = int(flat.max()) if flat.size else 0
    mn = int(flat.min()) if flat.size else 0
    if mn < 0 or mx > 50_000_000:
        ids, inv = np.unique(lab, return_inverse=True)
        out = inv.reshape(lab.shape)
        if ids[0] != 0:
            out = out + 1
        return out.astype(np.int32)
    present = np.bincount(flat, minlength=mx + 1) > 0
    lut = np.cumsum(present).astype(np.int32)  # id -> rank among present ids, counting 0 if present
    lut -= int(present[0])                      # background -> 0, objects -> 1..n
    return lut[lab]


def overlap_table(gt: np.ndarray, pred: np.ndarray):
    """Return (gt_ids, pred_ids, inter[ng, np], gt_sizes, pred_sizes) over non-zero ids."""
    gt = relabel_sequential(gt)
    pred = relabel_sequential(pred)
    ng, npd = int(gt.max()), int(pred.max())
    g = gt.ravel().astype(np.int64)
    p = pred.ravel().astype(np.int64)
    fg = (g > 0) | (p > 0)
    pair = g[fg] * (npd + 1) + p[fg]
    cnt = np.bincount(pair, minlength=(ng + 1) * (npd + 1)).reshape(ng + 1, npd + 1)
    gt_sizes = cnt.sum(1)[1:]
    pred_sizes = cnt.sum(0)[1:]
    inter = cnt[1:, 1:]
    return inter, gt_sizes, pred_sizes


def evaluate(gt: np.ndarray, pred: np.ndarray, thresholds=IOU_THRESHOLDS) -> dict:
    inter, gs, ps = overlap_table(gt, pred)
    ng, npd = inter.shape
    out = {"n_gt": ng, "n_pred": npd}
    if ng == 0 or npd == 0:
        for t in thresholds:
            out[f"f1@{t}"] = 1.0 if ng == npd else 0.0
            out[f"ap@{t}"] = out[f"f1@{t}"]
        out.update(tp=0, fp=npd, fn=ng, count_abs_err=abs(ng - npd), mean_matched_iou=0.0,
                   precision=1.0 if npd == 0 else 0.0, recall=1.0 if ng == 0 else 0.0)
        out["f1@0.5:0.95"] = float(np.mean([out[f"f1@{t}"] for t in thresholds]))
        out["ap@0.5:0.95"] = float(np.mean([out[f"ap@{t}"] for t in thresholds]))
        out.update(_categories(inter, gs, ps, np.zeros(0, int), np.zeros(0, int)))
        return out
    union = gs[:, None] + ps[None, :] - inter
    iou = inter / np.maximum(union, 1)
    for t in thresholds:
        tp = int((iou > t).sum())  # one-to-one for t >= 0.5
        fp, fn = npd - tp, ng - tp
        out[f"f1@{t}"] = 2 * tp / max(2 * tp + fp + fn, 1)
        out[f"ap@{t}"] = tp / max(tp + fp + fn, 1)
        if t == 0.5:
            out.update(tp=tp, fp=fp, fn=fn, precision=tp / npd, recall=tp / ng)
            gi, pi = np.nonzero(iou > t)
            out["mean_matched_iou"] = float(iou[gi, pi].mean()) if tp else 0.0
    out["f1@0.5:0.95"] = float(np.mean([out[f"f1@{t}"] for t in thresholds]))
    out["ap@0.5:0.95"] = float(np.mean([out[f"ap@{t}"] for t in thresholds]))
    out["count_abs_err"] = abs(ng - npd)
    gi, pi = np.nonzero(iou > 0.5)
    out.update(_categories(inter, gs, ps, gi, pi))
    return out


def _categories(inter, gs, ps, gi, pi) -> dict:
    """Error taxonomy at IoU 0.5.

    merge   : a predicted object that holds >=50% of the voxels of >=2 GT nuclei
    loose   : unmatched prediction that holds >=50% of exactly one GT nucleus (right object, bad boundary/too large)
    fragment: unmatched prediction lying mostly (>=50%) inside some GT nucleus (piece / partial duplicate)
    spurious: any other unmatched prediction (mostly background)
    GT side:
    split   : a GT nucleus that holds >=50% of the voxels of >=2 predicted objects
    poor_iou: unmatched GT nucleus >=50% covered by a single non-merge prediction (boundary error)
    missed  : unmatched GT nucleus not explained by merge/split/poor_iou
    """
    ng, npd = inter.shape
    if ng == 0 or npd == 0:
        return dict(err_merge_pred=0, err_merged_gt=0, err_split_gt=0, err_loose=0, err_poor_iou_gt=0,
                    err_spurious=int(npd), err_fragment=0, err_missed=int(ng))
    pst, gst = _status_arrays(inter, gs, ps, gi, pi)
    return dict(err_merge_pred=int((pst == "merge").sum()), err_merged_gt=int((gst == "merged").sum()),
                err_split_gt=int((gst == "split").sum()), err_loose=int((pst == "loose").sum()),
                err_poor_iou_gt=int((gst == "poor_iou").sum()), err_spurious=int((pst == "spurious").sum()),
                err_fragment=int((pst == "fragment").sum()), err_missed=int((gst == "missed").sum()))


def _status_arrays(inter, gs, ps, gi, pi):
    ng, npd = inter.shape
    mg = np.zeros(ng, bool); mg[gi] = True
    mp = np.zeros(npd, bool); mp[pi] = True
    gt_in_pred = inter / np.maximum(gs[:, None], 1)      # fraction of GT g inside pred p
    pred_in_gt = inter / np.maximum(ps[None, :], 1)      # fraction of pred p inside GT g
    covers = gt_in_pred > 0.5                            # pred p holds most of GT g
    n_cov = covers.sum(0)
    merge_pred = n_cov >= 2
    inside_any = pred_in_gt.max(0) >= 0.5
    pst = np.array(["tp"] * npd, dtype=object)
    um = ~mp
    pst[um & ~merge_pred & (n_cov == 1)] = "loose"
    pst[um & ~merge_pred & (n_cov == 0) & inside_any] = "fragment"
    pst[um & ~merge_pred & (n_cov == 0) & ~inside_any] = "spurious"
    pst[merge_pred] = "merge"
    gst = np.array(["tp"] * ng, dtype=object)
    merged = (covers & merge_pred[None, :]).any(1) & ~mg
    split = ((pred_in_gt >= 0.5).sum(1) >= 2) & ~mg
    poor = (covers & ~merge_pred[None, :]).any(1) & ~mg
    gst[~mg] = "missed"
    gst[poor] = "poor_iou"
    gst[split] = "split"
    gst[merged] = "merged"
    return pst, gst


def compare(gt: np.ndarray, init: np.ndarray, out: np.ndarray) -> dict:
    """What a refinement did relative to the initial (Cellpose) masks, at IoU 0.5.

    fixed        : GT nuclei unmatched in `init` and matched in `out`
    damaged      : GT nuclei matched in `init` and unmatched in `out`
    merge_fixed  : of the GT nuclei lost to a merge in `init`, how many are matched in `out`
    fp_removed   : of the spurious (background) predictions in `init`, how many have no voxel left in `out`
    """
    gt, init, out = relabel_sequential(gt), relabel_sequential(init), relabel_sequential(out)
    ng = int(gt.max())

    def matched(pred):
        inter, gs, ps = overlap_table(gt, pred)
        if inter.size == 0:
            return np.zeros(ng, bool), inter, gs, ps
        iou = inter / np.maximum(gs[:, None] + ps[None, :] - inter, 1)
        return (iou > 0.5).any(1), inter, gs, ps

    before, inter, gs, ps = matched(init)
    after = matched(out)[0]
    if inter.size:
        iou = inter / np.maximum(gs[:, None] + ps[None, :] - inter, 1)
        gi, pi = np.nonzero(iou > 0.5)
        pst, gst = _status_arrays(inter, gs, ps, gi, pi)
    else:
        pst = np.array(["spurious"] * int(init.max()), dtype=object)
        gst = np.array(["missed"] * ng, dtype=object)
    merged = gst == "merged"
    spurious_ids = np.nonzero(pst == "spurious")[0] + 1
    if len(spurious_ids):
        has_out = np.bincount(init.ravel(), weights=(out.ravel() > 0), minlength=int(init.max()) + 1) > 0
        fp_removed = int((~has_out[spurious_ids]).sum())
    else:
        fp_removed = 0
    return {"fixed": int((~before & after).sum()), "damaged": int((before & ~after).sum()),
            "merge_fixed": int((merged & after).sum()), "merge_total": int(merged.sum()),
            "fp_removed": fp_removed, "fp_total": int(len(spurious_ids))}


def per_object_status(gt: np.ndarray, pred: np.ndarray):
    """Per-object status for visualisation. Returns (gt_relabelled, pred_relabelled, gt_status, pred_status);
    status arrays are indexed by (id - 1)."""
    gtr, prr = relabel_sequential(gt), relabel_sequential(pred)
    inter, gs, ps = overlap_table(gtr, prr)
    ng, npd = inter.shape
    if ng and npd:
        iou = inter / np.maximum(gs[:, None] + ps[None, :] - inter, 1)
        gi, pi = np.nonzero(iou > 0.5)
        pst, gst = _status_arrays(inter, gs, ps, gi, pi)
    else:
        pst = np.array(["spurious"] * npd, dtype=object); gst = np.array(["missed"] * ng, dtype=object)
    return gtr, prr, gst, pst


def oracle_bounds(gt: np.ndarray, pred: np.ndarray) -> dict:
    """Upper bounds on what each post-processing operation could achieve with perfect decisions.

    oracle_filter : delete every unmatched prediction (perfect fragment / FP filter)
    oracle_merge  : for each GT, union all predictions lying mostly inside it (perfect merge)
    oracle_split  : replace each merge-prediction by its intersection with the GT nuclei it covers
    oracle_all    : merge + split, then filter
    """
    gtr, prr = relabel_sequential(gt), relabel_sequential(pred)
    inter, gs, ps = overlap_table(gtr, prr)
    ng, npd = inter.shape
    res = {}
    if ng == 0 or npd == 0:
        return {k: evaluate(gtr, prr)["f1@0.5"] for k in ["oracle_filter", "oracle_merge", "oracle_split", "oracle_all"]}
    pred_in_gt = inter / np.maximum(ps[None, :], 1)
    gt_in_pred = inter / np.maximum(gs[:, None], 1)

    def _merge(lab):
        owner = np.zeros(npd + 1, np.int64)
        owner[1:] = np.arange(1, npd + 1)
        best_g = pred_in_gt.argmax(0)
        mostly = pred_in_gt.max(0) >= 0.5
        # map all preds mostly inside the same GT to one representative id
        rep = {}
        for p in np.nonzero(mostly)[0]:
            g = best_g[p]
            rep.setdefault(g, p + 1)
            owner[p + 1] = rep[g]
        return owner[lab]

    def _split(lab):
        merge_pred = np.nonzero((gt_in_pred >= 0.5).sum(0) >= 2)[0] + 1
        out = lab.copy()
        nxt = int(lab.max()) + 1
        for p in merge_pred:
            m = lab == p
            gids = np.unique(gtr[m]); gids = gids[gids > 0]
            out[m] = 0
            for g in gids:
                out[m & (gtr == g)] = nxt; nxt += 1
        return out

    def _filter(lab):
        lab = relabel_sequential(lab)
        i2, g2, p2 = overlap_table(gtr, lab)
        if i2.size == 0:
            return lab
        iou = i2 / np.maximum(g2[:, None] + p2[None, :] - i2, 1)
        keep = np.zeros(lab.max() + 1, bool)
        keep[np.nonzero((iou > 0.5).any(0))[0] + 1] = True
        return np.where(keep[lab], lab, 0)

    res["oracle_filter"] = evaluate(gtr, _filter(prr))["f1@0.5"]
    res["oracle_merge"] = evaluate(gtr, _merge(prr))["f1@0.5"]
    res["oracle_split"] = evaluate(gtr, _split(prr))["f1@0.5"]
    def _shrink(lab):
        # perfect boundaries: every prediction holding >=50% of exactly one GT nucleus becomes that nucleus
        out = lab.copy()
        cov = gt_in_pred >= 0.5
        for p in np.nonzero(cov.sum(0) == 1)[0]:
            g = int(np.nonzero(cov[:, p])[0][0]) + 1
            out[out == p + 1] = 0
            out[gtr == g] = p + 1
        return out

    res["oracle_shrink"] = evaluate(gtr, _shrink(prr))["f1@0.5"]
    res["oracle_all"] = evaluate(gtr, _filter(_split(_merge(prr))))["f1@0.5"]
    return res
