"""Shared matplotlib style for the paper figures.

Palette: the validated categorical order (blue, orange, aqua, yellow) from the dataviz
reference palette; the exact/ground-truth line is a neutral ink so it never competes
with a series. Thin marks, recessive grid, direct labels where a legend would be busy.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8985"
GRID = "#e6e5e1"
SURFACE = "#fcfcfb"

ROUTE_COLOR = {"haberkorn": SERIES[0], "quantum_jump": SERIES[1], "post_selection": SERIES[2]}
ROUTE_SHORT = {"haberkorn": "route 1: Haberkorn", "quantum_jump": "route 2: quantum jump", "post_selection": "route 3: post-selection"}
MITIGATION_COLOR = {"raw": SERIES[0], "ZNE": SERIES[1], "PEC": SERIES[2]}


def setup() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "lines.linewidth": 1.6, "lines.markersize": 5.5, "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "medium", "legend.frameon": False, "legend.fontsize": 8,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def save(fig, stem: str, outdir) -> list[str]:
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        p = outdir / f"{stem}.{ext}"
        fig.savefig(p)
        paths.append(str(p))
    plt.close(fig)
    return paths
