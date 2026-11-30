"""Shared look for every presentation figure (palette, fonts, paths).

Colors follow one rule: the method we argue for (D, iterative agent) is the accent blue, the
one-shot agent (C) is orange, and the two baselines (A, B) are neutral grays. Every figure also
names each method in text (axis labels / legend), so color is never the only identity channel.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

# surfaces & text (toned, not pure white/black)
SURFACE = "#FBFBF8"
TEXT = "#1A1F2B"
TEXT_2 = "#5A6170"
GRID = "#E4E4DF"

# method colors (validated categorical slots: blue #257de0, orange #f47230; neutrals for baselines)
METHOD_COLOR = {"A": "#B8BCC4", "B": "#7D838F", "C": "#F47230", "D": "#257DE0"}
METHOD_LABEL = {
    "A": "A  Cellpose-SAM\n(raw)",
    "B": "B  Human\npipeline",
    "C": "C  One-shot\nagent",
    "D": "D  Iterative\nagent (ours)",
}
METHOD_SHORT = {"A": "A: Cellpose-SAM", "B": "B: Human pipeline", "C": "C: One-shot agent",
                "D": "D: Iterative agent"}
METHODS = ["A", "B", "C", "D"]


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.labelcolor": TEXT,
        "text.color": TEXT,
    })


def save(fig, name: str):
    out = FIG_DIR / name
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", out)
    return out


def load_json(rel: str):
    return json.loads((ROOT / rel).read_text())
