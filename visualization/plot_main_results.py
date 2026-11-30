"""Main result: mean per-volume F1@0.5 with 95% paired-bootstrap CI, on test and test_low.

Reads results/final_test.json and results/final_test_low.json (the one-time final run).
Output: figures/fig_main_results.png
"""
from style import METHODS, METHOD_COLOR, TEXT, TEXT_2, load_json, save, setup

import matplotlib.pyplot as plt

SPLITS = [("results/final_test.json", "test  (21 volumes, primary)"),
          ("results/final_test_low.json", "test_low  (33 volumes, low SNR)")]


def bar_panel(ax, res, title):
    boot = res["bootstrap"]
    xs = range(len(METHODS))
    means = [boot[m]["mean"] for m in METHODS]
    lo = [boot[m]["mean"] - boot[m]["ci95"][0] for m in METHODS]
    hi = [boot[m]["ci95"][1] - boot[m]["mean"] for m in METHODS]
    ax.bar(xs, means, width=0.56, color=[METHOD_COLOR[m] for m in METHODS], zorder=2)
    ax.errorbar(xs, means, yerr=[lo, hi], fmt="none", ecolor=TEXT, elinewidth=1.4, capsize=5, zorder=3)
    for x, m, h in zip(xs, means, hi):
        ax.text(x, m + h + 0.02, f"{m:.2f}", ha="center", va="bottom", fontsize=14,
                fontweight="bold" if METHODS[x] == "D" else "normal", color=TEXT)
    ax.set_xticks(list(xs), ["A\nCellpose-SAM", "B\nHuman pipe.", "C\nOne-shot", "D\nIterative"])
    ax.set_ylim(0, 1.22)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_title(title, pad=12)
    # D - C bracket
    dc = boot["D-C"]
    top = max(boot["C"]["ci95"][1], boot["D"]["ci95"][1]) + 0.13
    ax.plot([2, 2, 3, 3], [top - 0.02, top, top, top - 0.02], color=TEXT_2, lw=1.2)
    ax.text(3.35, top + 0.012, f"D − C = +{dc['mean']:.3f}\n95% CI [{dc['ci95'][0]:+.3f}, {dc['ci95'][1]:+.3f}]",
            ha="right", va="bottom", fontsize=11.5, color=TEXT)


def main():
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, (path, title) in zip(axes, SPLITS):
        bar_panel(ax, load_json(path), title)
    axes[0].set_ylabel("mean per-volume F1@0.5")
    fig.text(0.01, -0.04, "Error bars: 95% CI, paired bootstrap over volumes (10,000 resamples). "
             "Test sets evaluated once, after all methods were frozen.", fontsize=10.5, color=TEXT_2)
    fig.tight_layout()
    save(fig, "fig_main_results.png")


if __name__ == "__main__":
    main()
