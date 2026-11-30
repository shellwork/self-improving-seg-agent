"""Iteration trace of the agent (D, seed 0) vs. the 10 independent one-shot programs (C, seed 0).

Left part: D's train / val F1@0.5 per round (round 0 = raw Cellpose-SAM). Right strip: val F1@0.5 of
the 10 one-shot programs, which got the same starting feedback as D's round 1.
Reads runs/D_s0/eval/{train,val}_XXX.json, runs/D_s0/summary.json, runs/C_s0/summary.json.
Output: figures/fig_iteration.png
"""
from style import GRID, METHOD_COLOR, ROOT, SURFACE, TEXT, TEXT_2, load_json, save, setup

import json

import matplotlib.pyplot as plt
import numpy as np


def d_curve(split):
    vals = []
    for k in range(11):
        p = ROOT / "runs" / "D_s0" / "eval" / f"{split}_{k:03d}.json"
        vals.append(json.loads(p.read_text())["summary"]["mean_f1@0.5"])
    return np.array(vals)


def main():
    setup()
    train, val = d_curve("train"), d_curve("val")
    sel = load_json("runs/D_s0/summary.json")["selected_idx"]
    c_val = np.array([c["val_f1"] for c in load_json("runs/C_s0/summary.json")["candidates"]])

    fig, (ax, axc) = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True,
                                  gridspec_kw=dict(width_ratios=[5, 1.1], wspace=0.06))
    r = np.arange(11)
    blue = METHOD_COLOR["D"]
    light_blue = "#84B9F3"
    ax.plot(r, val, color=blue, lw=2.6, solid_capstyle="round", zorder=3)
    ax.plot(r, train, color=light_blue, lw=2.2, solid_capstyle="round", zorder=2)
    ax.scatter(r, val, s=46, color=blue, edgecolor=SURFACE, linewidth=2, zorder=4)
    ax.scatter(r, train, s=36, color=light_blue, edgecolor=SURFACE, linewidth=2, zorder=3)
    # direct labels at the right end
    ax.text(10.25, val[-1] + 0.005, "val (held out)", va="center", fontsize=12, color=TEXT)
    ax.text(10.25, train[-1] - 0.045, "train\n(agent's feedback)", va="center", fontsize=12, color=TEXT_2)
    # selected round
    ax.scatter([sel], [val[sel]], s=230, facecolor="none", edgecolor=TEXT, linewidth=1.6, zorder=5)
    ax.annotate(f"selected: round {sel}\nval {val[sel]:.3f}", (sel, val[sel]), xytext=(sel - 2.6, 1.0),
                fontsize=12, color=TEXT, arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=1))
    # best one-shot reference
    ax.axhline(c_val.max(), color=METHOD_COLOR["C"], lw=1.2, zorder=1)
    ax.text(10.0, c_val.max() - 0.035, f"best one-shot (val {c_val.max():.3f})",
            fontsize=11.5, color=TEXT_2, ha="right")
    # annotated events from the run (see REPORT.md, section 5/6)
    for k, txt, xy in [(2, "round 2: reads overlays, finds\ntwo opposite errors", (2.3, 0.55)),
                       (5, "round 5: reverts to round 3,\nadds constrained growth", (5.3, 0.45))]:
        ax.annotate(txt, (k, val[k]), xytext=xy, fontsize=10.5, color=TEXT_2,
                    arrowprops=dict(arrowstyle="-", color="#B8BCC4", lw=1, shrinkB=6))
    ax.set_xticks(r, ["0\nraw"] + [str(i) for i in r[1:]])
    ax.set_xlim(-0.4, 12.2)
    ax.set_xlabel("agent round (one train evaluation per round)")
    ax.set_ylabel("mean per-volume F1@0.5")
    ax.set_ylim(0.25, 1.06)
    ax.set_title("D: iterative agent improves with feedback, and it transfers to held-out val", pad=12)

    # one-shot strip
    jitter = np.linspace(-0.18, 0.18, len(c_val))
    axc.scatter(jitter, c_val, s=60, color=METHOD_COLOR["C"], edgecolor=SURFACE, linewidth=2, zorder=3)
    axc.set_xlim(-0.6, 0.6)
    axc.set_xticks([0], ["C: 10 one-shot\nprograms (val)"])
    axc.text(0, 0.30, f"mean {c_val.mean():.2f}\nsd {c_val.std(ddof=1):.2f}",
             ha="center", fontsize=11, color=TEXT_2)
    axc.spines["left"].set_visible(False)
    save(fig, "fig_iteration.png")


if __name__ == "__main__":
    main()
