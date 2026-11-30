"""Where the errors go: error counts on test (21 volumes, 455 GT nuclei), grouped into 3 classes.

  extra objects  = spurious (background) + fragment (piece inside a nucleus)      [prediction side]
  shape errors   = loose (too large / bad boundary) + merge + over-split GT
  missed nuclei  = GT nuclei not explained by any of the above                  [GT side]

Reads the final-run rows of results/evaluations.jsonl (tag 'final:<M>:<M>_s0', split 'test').
Output: figures/fig_error_types.png
"""
from style import METHODS, METHOD_COLOR, ROOT, TEXT, save, setup

import json
import sys

import matplotlib.pyplot as plt

GROUPS = [
    ("Extra objects\n(background FP + fragments)", ["sum_err_spurious", "sum_err_fragment"]),
    ("Shape errors\n(too large + merge + split)", ["sum_err_loose", "sum_err_merge_pred", "sum_err_split_gt"]),
    ("Missed nuclei", ["sum_err_missed"]),
]


def final_rows(split):
    rows = {}
    for line in (ROOT / "results" / "evaluations.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("split") == split and str(e.get("tag", "")).startswith("final:"):
            m = e["tag"].split(":")[1]
            rows[m] = e["summary"]  # last final row per method wins
    return rows


def main(split="test"):
    setup()
    rows = final_rows(split)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, (title, keys) in zip(axes, GROUPS):
        vals = [sum(rows[m][k] for k in keys) for m in METHODS]
        ys = list(range(len(METHODS)))[::-1]
        ax.barh(ys, vals, height=0.56, color=[METHOD_COLOR[m] for m in METHODS], zorder=2)
        for y, v, m in zip(ys, vals, METHODS):
            ax.text(v + max(vals) * 0.02, y, str(v), va="center", fontsize=13, color=TEXT,
                    fontweight="bold" if m == "D" else "normal")
        ax.set_yticks(ys, ["A  Cellpose-SAM", "B  Human pipe.", "C  One-shot", "D  Iterative"])
        ax.set_xlim(0, max(vals) * 1.22)
        ax.set_title(title, fontsize=13.5, pad=10)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=10)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.suptitle(f"Error counts on {split} (sum over volumes; each panel has its own scale)",
                 x=0.01, ha="left", fontsize=12, color="#5A6170", y=1.02)
    fig.tight_layout()
    save(fig, f"fig_error_types{'' if split == 'test' else '_' + split}.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
