import json

import protocol


def entry(idx, f1, damaged, valid=True):
    return {"idx": idx, "train": {"valid": valid}, "val": {"valid": valid, "mean_f1@0.5": f1, "sum_damaged": damaged}}


def test_select_highest_f1():
    assert protocol.select([entry(0, 0.5, 0), entry(1, 0.7, 9), entry(2, 0.6, 0)])["idx"] == 1


def test_select_ties_fewer_damaged_then_lower_index():
    assert protocol.select([entry(0, 0.7, 3), entry(1, 0.7, 1), entry(2, 0.7, 1)])["idx"] == 1


def test_select_skips_invalid():
    assert protocol.select([entry(0, 0.9, 0, valid=False), entry(1, 0.2, 0)])["idx"] == 1


def test_splits_embryo_disjoint():
    s = json.loads(protocol.SPLITS_FILE.read_text())
    emb = {k: {n.rsplit("_", 1)[0] for n in s[k]} for k in ("train", "val", "test", "test_low")}
    keys = list(emb)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            assert not emb[a] & emb[b], (a, b)
    assert not {n.rsplit("_", 1)[0] for n in s["ft"]} & (emb["val"] | emb["test"])
