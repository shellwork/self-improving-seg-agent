"""Re-create the embryo-disjoint splits (splits.json at the repository root) from the official BlastoSPIM 1.0 zips.

  python make_splits.py --check     # rebuild and compare with the frozen splits.json (exit 1 if different)
  python make_splits.py --write     # (re)write splits.json -- only before any method has been frozen

Procedure (decided before any model was compared; uses annotations only to count nuclei in *train* volumes):
  1. official train: count nuclei in every volume (masks read from the remote zip; cached in data/meta/).
     Keep volumes with >= MIN_NUCLEI nuclei; group them by embryo (name prefix before the last '_').
  2. shuffle the sorted embryo list with random.Random(SEED); the first N_TRAIN_EMBRYOS embryos form `train`
     (one random volume each), the remaining embryos form the fine-tuning pool (one random volume each).
  3. test     = official test_modSNR volumes whose embryo is not in train          (primary)
     test_low = official test_lowSNR volumes whose embryo is not in train          (secondary)
     val      = official val volumes whose embryo is in neither train nor test
     ft       = fine-tuning pool volumes whose embryo is in neither val nor test
The official split is by time point (every embryo appears in train), hence the re-split by embryo.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
STATS = ROOT / "data" / "meta" / "train_mask_stats.json"
SPLITS = ROOT / "splits.json"
TRAIN_URL = "https://blastospim.flatironinstitute.org/sample/BlastoSPIM1_train.zip"
ZIPS = {"val": "BlastoSPIM1_val.zip", "test": "BlastoSPIM1_test_modSNR.zip", "test_low": "BlastoSPIM1_test_lowSNR.zip"}
SEED, MIN_NUCLEI, N_TRAIN_EMBRYOS = 0, 8, 16
SMOKE = ["T2_016"]
DOC = "embryo-disjoint splits of BlastoSPIM 1.0 (see src/protocol.py). Frozen: do not edit."


def embryo(name: str) -> str:
    return name.rsplit("_", 1)[0]


def volumes(members) -> list[str]:
    """Volume names in archive order (order matters for the seeded draw)."""
    seen = []
    for m in members:
        n = m.split("/")[0]
        if n not in seen:
            seen.append(n)
    return seen


def train_stats() -> dict:
    """{volume: n_nuclei} for the official train split, in archive order. Cached (the masks are ~42 MB remote)."""
    if STATS.exists():
        return {k: v["n_nuclei"] for k, v in json.loads(STATS.read_text()).items()}
    from remotezip import RemoteZip
    with RemoteZip(TRAIN_URL) as z:
        names = [i.filename for i in z.infolist() if "/masks/" in i.filename]

    def count(member):
        import time
        for attempt in range(5):  # remote reads occasionally fail (DNS / connection resets)
            try:
                with RemoteZip(TRAIN_URL) as z:
                    m = np.load(io.BytesIO(z.read(member)))
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
        ids = np.unique(m)
        return member.split("/")[0], {"shape": list(m.shape), "n_nuclei": int((ids > 0).sum()), "max_id": int(m.max())}

    with ThreadPoolExecutor(4) as ex:
        res = dict(ex.map(count, names))
    STATS.parent.mkdir(parents=True, exist_ok=True)
    STATS.write_text(json.dumps(res, indent=1))
    return {k: v["n_nuclei"] for k, v in res.items()}


def build() -> dict:
    stats = train_stats()
    by_emb = defaultdict(list)
    for n, k in stats.items():
        if k >= MIN_NUCLEI:
            by_emb[embryo(n)].append(n)
    embs = sorted(by_emb)
    rng = random.Random(SEED)
    rng.shuffle(embs)
    train_emb, pool_emb = embs[:N_TRAIN_EMBRYOS], embs[N_TRAIN_EMBRYOS:]
    train = [rng.choice(by_emb[e]) for e in train_emb]
    pool = [rng.choice(by_emb[e]) for e in pool_emb]

    official = {k: volumes(i.filename for i in zipfile.ZipFile(RAW / z).infolist()) for k, z in ZIPS.items()}
    tr_e = set(train_emb)
    test = [n for n in official["test"] if embryo(n) not in tr_e]
    test_e = {embryo(n) for n in test}
    test_low = [n for n in official["test_low"] if embryo(n) not in tr_e]
    val = [n for n in official["val"] if embryo(n) not in tr_e | test_e]
    val_e = {embryo(n) for n in val}
    ft = [n for n in pool if embryo(n) not in test_e | val_e]
    return {"_doc": DOC, "train": sorted(train), "val": sorted(val), "test": sorted(test),
            "test_low": sorted(test_low), "ft": sorted(ft), "smoke": SMOKE}


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    a = ap.parse_args()
    new = build()
    if a.write:
        if (ROOT / "frozen.json").exists():
            sys.exit("methods are already frozen; refusing to rewrite splits.json")
        SPLITS.write_text(json.dumps(new, indent=1))
        print("wrote", SPLITS, {k: len(v) for k, v in new.items() if k != "_doc"})
        return
    old = json.loads(SPLITS.read_text())
    diff = [k for k in new if k != "_doc" and new[k] != old.get(k)]
    print({k: len(v) for k, v in new.items() if k != "_doc"})
    if diff:
        print("MISMATCH in", diff)
        sys.exit(1)
    print("splits.json reproduced exactly")


if __name__ == "__main__":
    main()
