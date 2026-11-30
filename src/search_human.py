"""Method B: human-designed pipeline (programs/B_human.py) with BUDGET fixed configurations.

Configuration 0 = the default PARAMS; configurations 1..BUDGET-1 are drawn once from GRID with a fixed seed
and written to results/B_configs.json. All are evaluated on train; one is selected on val with the protocol
rule (protocol.select). The selected configuration is materialised as programs/B_selected.py (PARAMS baked in),
which is the file that gets frozen.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import protocol
from evaluator import evaluate_program, log_call

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "programs" / "B_human.py"
GRID = dict(
    stitch_iou=[0.25, 0.35, 0.5, 0.65],
    merge_prob=[float("inf"), 0.0, 1.0, 2.0, 3.0],
    merge_contact=[0.1, 0.2, 0.4],
    min_volume_um3=[0, 100, 300, 600, 1000],
    min_z_planes=[1, 2, 3, 4],
    min_mean_prob=[-10.0, -1.0, 0.0, 1.0, 2.0],
    shrink_prob=[-100.0, 0.5, 1.0, 2.0, 3.0],
)


def configs(budget: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    return [{}] + [{k: rng.choice(v) for k, v in GRID.items()} for _ in range(budget - 1)]


def materialise(params: dict, dst: Path):
    """Write B_human.py with the selected values baked into PARAMS (so the frozen file needs no arguments)."""
    src = BASE.read_text()
    for k, v in params.items():
        val = "float('inf')" if v == float("inf") else repr(v)
        src, n = re.subn(rf"(\n    {k}=)[^,]+,", rf"\g<1>{val},", src, count=1)
        assert n == 1, f"could not set {k}"
    dst.write_text(f"# Method B, selected configuration: {json.dumps(params, default=str)}\n" + src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=protocol.BUDGET)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert a.budget <= protocol.BUDGET
    cands = configs(a.budget, a.seed)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "B_configs.json").write_text(json.dumps(cands, indent=1, default=str))
    log = []
    for i, p in enumerate(cands):
        tr = evaluate_program(str(BASE), protocol.FEEDBACK_SPLIT, params=p)["summary"]
        log_call(str(BASE), protocol.FEEDBACK_SPLIT, f"B_{i:02d}", tr)
        va = {"valid": False, "error": "invalid on train"}
        if tr["valid"]:
            va = evaluate_program(str(BASE), protocol.SELECTION_SPLIT, params=p)["summary"]
            log_call(str(BASE), protocol.SELECTION_SPLIT, f"B_{i:02d}", va)
        log.append({"idx": i, "params": p, "train": tr, "val": va})
        print(f"B_{i:02d}: train F1={tr.get('mean_f1@0.5', float('nan')):.4f} "
              f"val F1={va.get('mean_f1@0.5', float('nan')):.4f} {p}", flush=True)
        (ROOT / "results" / "B_selection.json").write_text(json.dumps(log, indent=1, default=float))
    best = protocol.select(log)
    materialise(best["params"], ROOT / "programs" / "B_selected.py")  # {} = defaults of B_human.py
    summ = {"selected": f"B_{best['idx']:02d}", "params": best["params"], "program": "programs/B_selected.py",
            "rule": "val mean F1@0.5; ties: fewer damaged, lower index"}
    (ROOT / "results" / "B_selection_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
