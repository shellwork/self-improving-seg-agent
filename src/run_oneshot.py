"""Method C: one-shot generation without feedback (see protocol.py).

For each seed s we make K = protocol.K_ONESHOT independent agent calls (runs/C_s{s}/k00 .. k{K-1}).
Every call sees the same initial package as D's first round (TASK.md, the start program, its train feedback and
overlays) and gets no feedback on its own program. From the same K programs we derive two methods:

  C    (single)       the first call's program, k00, used as is (no selection). Pre-registered primary
                      comparison D - C. Matches the proposal: "value of feedback beyond one-shot generation".
  C10  (best-of-K)    the best of the K programs on val (protocol.select). Same number of candidates and the
                      same selection as D, so D - C10 isolates the effect of feedback itself. Descriptive.

  python run_oneshot.py --seeds 0            -> runs/C_s0/{start,k00..k09}, runs/C_s0/summary.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import protocol
from agent_loop import prepare_start, run

ROOT = Path(__file__).resolve().parents[1]


def run_seed(seed: int, k: int, parallel: int, start: Path) -> dict:
    sdir = ROOT / "runs" / f"C_s{seed}"
    start_dir = sdir / "start"
    prepare_start(start_dir, start)  # candidate 0 is evaluated once and shared by the K calls
    names = [f"k{j:02d}" for j in range(k)]
    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(lambda n: run(sdir / n, 1, True, start, select_start=False, start_from=start_dir), names))
    cands = []
    for j, n in enumerate(names):
        e = json.loads((sdir / n / "log.json").read_text())[1]
        cands.append({"idx": j, "run": n, "program": str(sdir / n / "workspace" / "program_001.py"),
                      "train": e["train"], "val": e["val"], "cost_usd": (e["agent"] or {}).get("cost_usd")})
    single = cands[0]
    try:
        best = protocol.select(cands)
    except ValueError:
        best = None
    summ = {"seed": seed, "k": k,
            "C_single": {"run": single["run"], "program": single["program"], "valid": single["train"].get("valid"),
                         "val_f1": single["val"].get("mean_f1@0.5")},
            "C10_bestof": None if best is None else {"run": best["run"], "program": best["program"],
                                                     "val_f1": best["val"].get("mean_f1@0.5")},
            "candidates": [{"run": c["run"], "valid": c["train"].get("valid"),
                            "train_f1": c["train"].get("mean_f1@0.5"), "val_f1": c["val"].get("mean_f1@0.5"),
                            "cost_usd": c["cost_usd"]} for c in cands],
            "total_cost_usd": sum(c["cost_usd"] or 0 for c in cands),
            "selection_rule": "C10: val mean F1@0.5; ties: fewer damaged, lower index"}
    (sdir / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps({k_: v for k_, v in summ.items() if k_ != "candidates"}, indent=1, default=float))
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(protocol.N_SEEDS)))
    ap.add_argument("--k", type=int, default=protocol.K_ONESHOT)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--start", default=str(ROOT / "programs" / "A_identity.py"))
    a = ap.parse_args()
    assert a.k <= protocol.BUDGET
    for s in a.seeds:
        run_seed(s, a.k, a.parallel, Path(a.start))


if __name__ == "__main__":
    main()
