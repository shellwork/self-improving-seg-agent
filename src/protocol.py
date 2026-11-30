"""Experimental protocol, fixed before any test annotation is read (ported from nucleus_bench).

Splits (embryo-disjoint, see splits.json at the repository root):
  train     agent feedback (scores + overlays) and B's configurations      -> was "dev"
  val       candidate selection only (hidden from the agent)                -> was "sel"
  test      PRIMARY result: official test_modSNR, embryos not in train
  test_low  SECONDARY result: official test_lowSNR (harder, noisier condition), embryos not in train
  ft        annotated pool for the optional fine-tuning reference (method E), embryos not in val/test

Rules
  - Primary comparison: D - C on mean per-volume F1@0.5 on `test`. Everything else (incl. D - C10) is descriptive.
  - `test` and `test_low` are reported separately and never pooled.
  - B, C, D: at most BUDGET candidate evaluations on train per run (B: BUDGET fixed configurations).
  - During development a crash / timeout / invalid output on ANY volume makes the candidate INVALID
    (a failed execution); invalid candidates cannot be selected.
  - Selection on val: highest mean F1@0.5, ties broken by fewer damaged nuclei, then lower candidate index.
  - C is run with the same number of seeds as D. Per seed, K_ONESHOT independent one-shot calls are made
    (each sees D's first-round package, none sees any feedback):
      C   = the first call's program, used as is (no selection)              -> primary D - C
      C10 = the best of the K programs on val (same rule and same number of candidates as D)
            -> D - C10 isolates the effect of feedback itself (descriptive)
  - Final run: a crash / invalid output on a volume falls back to the initial (Cellpose) masks for that
    volume and is counted as a failure. A multi-seed method scores the per-volume mean over its programs.
  - 95% CIs: percentile bootstrap, N_BOOT draws, volumes paired across methods, programs of a multi-seed
    method resampled independently.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS_FILE = ROOT / "splits.json"
BACKBONE_FILE = ROOT / "backbone.json"
FROZEN_FILE = ROOT / "frozen.json"
MANIFEST_FILE = ROOT / "final_methods.json"
EVAL_LOG = ROOT / "results" / "evaluations.jsonl"
FINAL_LOCK = ROOT / "results" / "final_test.lock"

FEEDBACK_SPLIT = "train"
SELECTION_SPLIT = "val"
TEST_SPLITS = ("test", "test_low")
PRIMARY_SPLIT = "test"
ALL_SPLITS = ("train", "val", "test", "test_low", "ft", "smoke")

PRIMARY_METRIC = "mean_f1@0.5"
BUDGET = 10
N_SEEDS = 3
K_ONESHOT = BUDGET  # one-shot calls per C seed (C10 = best of these on val)
N_BOOT, BOOT_SEED = 10000, 16824
METHODS = ("A", "B", "C", "D")          # required for the final run
OPTIONAL_METHODS = ("C10",)              # descriptive, reported if frozen
ALL_METHODS = ("A", "B", "C", "C10", "D")
PAIRS = [("D", "C"), ("D", "C10"), ("C10", "C"), ("D", "B"), ("D", "A"), ("C", "B"), ("C", "A"), ("B", "A")]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_names(split: str) -> list[str]:
    splits = json.loads(SPLITS_FILE.read_text())
    if split not in splits:
        raise KeyError(f"unknown split '{split}' (known: {sorted(splits)})")
    return list(splits[split])


def selection_key(entry: dict):
    """Sort key implementing the selection rule; `entry` = {"idx", "val": summary}. Larger is better."""
    s = entry["val"]
    return (s.get(PRIMARY_METRIC, float("-inf")), -s.get("sum_damaged", 0), -entry["idx"])


def select(entries: list[dict]) -> dict:
    """Pick the final candidate among valid ones (valid on both train and val)."""
    valid = [e for e in entries if e.get("train", {}).get("valid") and e.get("val", {}).get("valid")]
    if not valid:
        raise ValueError("no valid candidate")
    return max(valid, key=selection_key)
