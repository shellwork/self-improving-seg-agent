import numpy as np

import metrics


def blobs():
    gt = np.zeros((10, 40, 40), np.int32)
    gt[2:6, 2:10, 2:10] = 1
    gt[2:6, 12:20, 2:10] = 2
    gt[2:6, 25:35, 25:35] = 3
    gt[2:6, 2:6, 25:29] = 4
    return gt


def test_identity_is_perfect():
    gt = blobs()
    r = metrics.evaluate(gt, gt)
    assert r["f1@0.5"] == 1 and r["f1@0.5:0.95"] == 1 and r["precision"] == 1 and r["recall"] == 1
    assert r["count_abs_err"] == 0


def test_label_ids_do_not_matter():
    gt = blobs()
    pred = np.where(gt > 0, gt * 7 + 3, 0)
    assert metrics.evaluate(gt, pred)["f1@0.5"] == 1


def test_error_taxonomy():
    gt = blobs()
    pr = np.zeros_like(gt)
    pr[2:6, 2:20, 2:10] = 1                      # merge of GT 1 and 2
    pr[2:6, 25:35, 25:30] = 2                    # GT 3 split in two halves
    pr[2:6, 25:35, 30:35] = 3
    pr[7:9, 30:35, 0:5] = 5                      # spurious (background)
    pr[1:8, 0:10, 22:35] = 6                     # loose: holds GT 4 but far too large
    r = metrics.evaluate(gt, pr)
    assert r["tp"] == 0
    assert r["err_merge_pred"] == 1 and r["err_merged_gt"] == 2
    assert r["err_split_gt"] == 1 and r["err_fragment"] == 2
    assert r["err_spurious"] == 1 and r["err_loose"] == 1 and r["err_poor_iou_gt"] == 1


def test_compare_fixed_damaged():
    gt = blobs()
    init = gt.copy()
    init[2:6, 2:20, 2:10] = 1                    # GT 1+2 merged in the initial masks
    init[7:9, 30:35, 0:5] = 9                    # spurious
    out = gt.copy()                              # perfect refinement ...
    out[gt == 4] = 0                             # ... that deletes GT 4
    c = metrics.compare(gt, init, out)
    assert c["fixed"] == 2 and c["merge_fixed"] == 2 and c["merge_total"] == 2
    assert c["damaged"] == 1
    assert c["fp_removed"] == 1 and c["fp_total"] == 1


def test_oracle_bounds_ordered():
    gt = blobs()
    pr = gt.copy()
    pr[7:9, 30:35, 0:5] = 9
    o = metrics.oracle_bounds(gt, pr)
    assert o["oracle_filter"] == 1.0
    assert o["oracle_filter"] >= metrics.evaluate(gt, pr)["f1@0.5"]
