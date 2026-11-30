"""Final comparison of the frozen programs (ported from nucleus_bench/bench/final.py, adapted to 3D).

  python final.py freeze A ../programs/A_identity.py
  python final.py freeze B ../programs/B_selected.py
  python final.py freeze C   <C_single.program of runs/C_s*/summary.json>   one program per seed
  python final.py freeze C10 <C10_bestof.program of runs/C_s*/summary.json> one program per seed (optional)
  python final.py freeze D ../runs/D_s0/workspace/program_XXX.py ...      selected program of each seed
  python final.py run --split val            dry run (repeatable) on train or val
  python final.py run --final                test and test_low, ONCE; needs A, B, C, D frozen

Rules: see protocol.py (primary = D - C, mean per-volume F1@0.5, split `test`; test and test_low separate;
failed volumes fall back to the initial masks and are counted; multi-seed methods use the per-volume mean
over programs; paired percentile bootstrap with programs resampled).
Frozen programs are copied to programs/frozen/ so later edits of run directories cannot change them.
"""
from __future__ import annotations

import argparse
import datetime
import json
import shutil
import sys
from pathlib import Path

import numpy as np

import protocol
from evaluator import evaluate_program, log_call

ROOT = protocol.ROOT
FROZEN_DIR = ROOT / "programs" / "frozen"
REPORT_KEYS = ["f1@0.5", "f1@0.5:0.95", "precision", "recall", "count_abs_err", "fixed", "damaged",
               "merge_fixed", "fp_removed"]


def cache_fingerprint() -> str:
    """Names + sizes of the cached backbone outputs of all splits (re-running the backbone changes it)."""
    import hashlib
    h = hashlib.sha256()
    for split in ("train", "val", "test", "test_low"):
        d = ROOT / "data" / "cache" / "cpsam" / split
        for n in protocol.split_names(split):
            f = d / f"{n}.npz"
            h.update(f"{split}/{n}:{f.stat().st_size if f.exists() else -1}".encode())
    return h.hexdigest()


def protocol_state() -> dict:
    return {"splits_sha256": protocol.sha256(protocol.SPLITS_FILE),
            "backbone_sha256": protocol.sha256(protocol.BACKBONE_FILE),
            "cache_fingerprint": cache_fingerprint()}


def load_manifest() -> dict:
    return json.loads(protocol.MANIFEST_FILE.read_text()) if protocol.MANIFEST_FILE.exists() else {}


def freeze(method: str, programs: list[str]):
    if method not in protocol.ALL_METHODS:
        sys.exit(f"method must be one of {protocol.ALL_METHODS}")
    if protocol.FINAL_LOCK.exists():
        sys.exit("the final run has already happened; refusing to change frozen methods")
    FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, p in enumerate(programs):
        src = Path(p).resolve()
        dst = FROZEN_DIR / f"{method}_s{i}.py"
        shutil.copy(src, dst)
        entries.append({"file": str(dst.relative_to(ROOT)), "source": str(src), "sha256": protocol.sha256(dst)})
    man = load_manifest()
    man[method] = entries
    protocol.MANIFEST_FILE.write_text(json.dumps(man, indent=1))
    frozen = json.loads(protocol.FROZEN_FILE.read_text()) if protocol.FROZEN_FILE.exists() else {}
    state = protocol_state()
    if frozen.get("protocol") and frozen["protocol"] != state:
        sys.exit("splits / backbone / cache changed since the first freeze; refusing (see frozen.json)")
    frozen.setdefault("date", datetime.date.today().isoformat())
    frozen["protocol"] = state
    frozen.setdefault("methods", {})[method] = entries
    protocol.FROZEN_FILE.write_text(json.dumps(frozen, indent=1))
    print(f"frozen {method}: {[e['file'] for e in entries]}")


def check_frozen(require_all: bool):
    man = load_manifest()
    missing = [m for m in protocol.METHODS if m not in man]
    if require_all and missing:
        sys.exit(f"not frozen yet: {missing}")
    frozen = json.loads(protocol.FROZEN_FILE.read_text()) if protocol.FROZEN_FILE.exists() else {}
    if frozen.get("protocol") != protocol_state():
        sys.exit("splits / backbone / cache differ from frozen.json")
    for m, entries in man.items():
        for e in entries:
            if protocol.sha256(ROOT / e["file"]) != e["sha256"]:
                sys.exit(f"{e['file']} changed after freezing")
    return man


def score(man: dict, split: str, tag: str) -> dict:
    """-> {method: {"per_volume": {key: array[n_programs, n_volumes]}, "failures": int}}"""
    names = protocol.split_names(split)
    out = {}
    for m in protocol.ALL_METHODS:
        if m not in man:
            continue
        mats = {k: [] for k in REPORT_KEYS}
        fails = 0
        for e in man[m]:
            res = evaluate_program(str(ROOT / e["file"]), split, fallback=True)
            log_call(str(ROOT / e["file"]), split, f"{tag}:{m}:{Path(e['file']).stem}", res["summary"])
            byname = {r["name"]: r for r in res["per_volume"]}
            for k in REPORT_KEYS:
                mats[k].append([byname[n][k] for n in names])
            fails += res["summary"]["n_failed"]
        out[m] = {"per_volume": {k: np.array(v, float) for k, v in mats.items()}, "failures": fails}
        print(f"  {split} {m}: F1@0.5 = {out[m]['per_volume']['f1@0.5'].mean():.4f} "
              f"({len(man[m])} program(s), {fails} failed volume(s))", flush=True)
    return out


def bootstrap(scores: dict, key: str = "f1@0.5") -> dict:
    rng = np.random.default_rng(protocol.BOOT_SEED)
    mats = {m: s["per_volume"][key] for m, s in scores.items()}
    n_vol = next(iter(mats.values())).shape[1]
    draws = {m: np.empty(protocol.N_BOOT) for m in mats}
    for b in range(protocol.N_BOOT):
        vi = rng.integers(0, n_vol, n_vol)  # volumes paired across methods
        for m, M in mats.items():
            pi = rng.integers(0, M.shape[0], M.shape[0])  # programs (seeds) resampled per method
            draws[m][b] = M[pi][:, vi].mean()
    res = {}
    for m, M in mats.items():
        res[m] = {"mean": float(M.mean()), "ci95": [float(np.percentile(draws[m], 2.5)),
                                                    float(np.percentile(draws[m], 97.5))]}
    for x, y in protocol.PAIRS:
        if x in mats and y in mats:
            d = draws[x] - draws[y]
            res[f"{x}-{y}"] = {"mean": float(mats[x].mean() - mats[y].mean()),
                               "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                               "p_le_0": float((d <= 0).mean())}
    return res


def report(split: str, scores: dict, boot: dict) -> str:
    lines = [f"# {split} ({next(iter(scores.values()))['per_volume']['f1@0.5'].shape[1]} volumes)\n",
             "| method | programs | F1@0.5 [95% CI] | F1@0.5:0.95 | precision | recall | count err | fixed | damaged | failed vols |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for m, s in scores.items():
        pv = s["per_volume"]
        b = boot[m]
        lines.append(f"| {m} | {pv['f1@0.5'].shape[0]} | {b['mean']:.3f} [{b['ci95'][0]:.3f}, {b['ci95'][1]:.3f}] | "
                     f"{pv['f1@0.5:0.95'].mean():.3f} | {pv['precision'].mean():.3f} | {pv['recall'].mean():.3f} | "
                     f"{pv['count_abs_err'].mean():.1f} | {pv['fixed'].sum(1).mean():.0f} | {pv['damaged'].sum(1).mean():.0f} | "
                     f"{s['failures']} |")
    lines += ["", "| difference (F1@0.5) | mean | 95% CI | P(diff <= 0) |", "|---|---|---|---|"]
    for x, y in protocol.PAIRS:
        k = f"{x}-{y}"
        if k in boot:
            star = " (primary)" if k == "D-C" and split == protocol.PRIMARY_SPLIT else ""
            lines.append(f"| {k}{star} | {boot[k]['mean']:+.3f} | [{boot[k]['ci95'][0]:+.3f}, {boot[k]['ci95'][1]:+.3f}] | "
                         f"{boot[k]['p_le_0']:.3f} |")
    return "\n".join(lines)


def run(splits: list[str], final: bool):
    man = check_frozen(require_all=final)
    if final:
        if protocol.FINAL_LOCK.exists():
            sys.exit(f"{protocol.FINAL_LOCK} exists: the final run happened already (delete it only after a crash, "
                     f"and report it)")
        protocol.FINAL_LOCK.parent.mkdir(exist_ok=True)
        protocol.FINAL_LOCK.write_text(json.dumps({"started": datetime.datetime.now().isoformat(timespec="seconds"),
                                                   "manifest": man, "protocol": protocol_state()}, indent=1))
    prefix = "final" if final else "dryrun"
    for split in splits:
        scores = score(man, split, prefix)
        boot = bootstrap(scores)
        md = report(split, scores, boot)
        (ROOT / "results" / f"{prefix}_{split}.md").write_text(md)
        (ROOT / "results" / f"{prefix}_{split}.json").write_text(json.dumps(
            {"bootstrap": boot, "failures": {m: s["failures"] for m, s in scores.items()},
             "per_volume_f1": {m: s["per_volume"]["f1@0.5"].tolist() for m, s in scores.items()},
             "volumes": protocol.split_names(split)}, indent=1))
        print(md, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("method")
    f.add_argument("programs", nargs="+")
    r = sub.add_parser("run")
    r.add_argument("--split", choices=["train", "val"], default="val")
    r.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if a.cmd == "freeze":
        freeze(a.method, a.programs)
    else:
        run(list(protocol.TEST_SPLITS) if a.final else [a.split], a.final)


if __name__ == "__main__":
    main()
