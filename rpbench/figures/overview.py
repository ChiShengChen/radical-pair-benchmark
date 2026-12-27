"""Overview figure: from the bird to the benchmark verdict.

Panel (a) is context only and no part of the benchmark. The bird and brain drawing was made with an AI image
generator; the Cluster N sketch follows Mouritsen et al. (2005) and marks an approximate region. Panels (b) and (c)
show the benchmark model and its circuit, panel (d) plots two stored hardware runs.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, ConnectionPatch, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as PlotPath

from rpbench.figures import style
from rpbench.io_hdf5 import load_results
from rpbench.results import REPO_ROOT, RESULTS_ROOT

OUT = REPO_ROOT / "figures"
ROBIN = Path(__file__).resolve().parent / "assets" / "robin_brain.png"
INK, MUTED, RULE = "#172F3E", "#546A73", "#CAD5D8"
BLUE, RUST, BLUE_LIGHT, RUST_LIGHT = "#1D617F", "#B04D31", "#ECF3F6", "#F9EEE8"
DASH = (0, (3, 2))
W, H = 6.38, 4.55  # the text width of the paper, so font sizes are the printed ones


def _panel(fig: Figure, x: float, y: float, letter: str, title: str) -> None:
    fig.text(x, y, f"({letter})", fontsize=8.5, weight="bold", color=INK)
    fig.text(x + 0.036, y, title, fontsize=8.5, weight="bold", color=INK)


def _bird(fig: Figure) -> None:
    bird = fig.add_axes((0.005, 0.615, 0.400, 0.281))
    bird.imshow(plt.imread(ROBIN), extent=(0, 2, 0, 1), interpolation="lanczos")
    bird.set_axis_off()
    inset = fig.add_axes((0.430, 0.668, 0.170, 0.172))
    inset.set(xlim=(4, 98), ylim=(12, 71))
    inset.set_axis_off()
    cubic = [PlotPath.CURVE4] * 3
    codes = [PlotPath.MOVETO, *cubic * 4, PlotPath.CLOSEPOLY]
    tissue = PlotPath([(9, 34), (9, 53), (31, 67), (55, 65), (73, 64), (93, 57), (94, 47),
                       (97, 34), (83, 24), (61, 20), (43, 17), (14, 21), (9, 34), (9, 34)], codes)
    region = PlotPath([(15, 43), (20, 55), (33, 61), (48, 62), (47, 54), (44, 42), (43, 35),
                       (40, 29), (26, 27), (20, 31), (15, 34), (13, 38), (15, 43), (15, 43)], codes)
    interface = PlotPath([(10, 42), (36, 45), (66, 50), (93, 47)], [PlotPath.MOVETO, *cubic])
    inset.add_patch(PathPatch(tissue, facecolor="#F2F5F6", edgecolor=RULE, linewidth=0.8))
    inset.add_patch(PathPatch(region, facecolor=RUST_LIGHT, edgecolor=RUST, linewidth=0.9, linestyle=DASH))
    inset.add_patch(PathPatch(interface, facecolor="none", edgecolor="#A9B8BD", linewidth=0.6))
    inset.text(31, 51, "H", fontsize=7, weight="bold", color=RUST, ha="center", va="center")
    inset.text(29, 36, "MD", fontsize=7, weight="bold", color=RUST, ha="center", va="center")
    bird.add_patch(Rectangle((1.41, 0.60), 0.15, 0.18, edgecolor=RUST, fill=False, linewidth=0.9, linestyle=DASH))
    fig.add_artist(ConnectionPatch((1.56, 0.78), (24, 57), coordsA=bird.transData, coordsB=inset.transData,
                                   color=RUST, linewidth=0.7, linestyle=DASH, zorder=3))
    fig.text(0.515, 0.872, "Cluster N", fontsize=8, weight="bold", color=RUST, ha="center")
    fig.text(0.515, 0.848, "visual forebrain", fontsize=6.5, color=MUTED, ha="center")
    fig.text(0.515, 0.640, "caudal           rostral", fontsize=6.5, color=MUTED, ha="center")
    fig.text(0.300, 0.596, "brain (enlarged)", fontsize=6.5, color=MUTED, ha="center")
    # The radical pair is proposed to form in the retina, so the eye is what panel (b) refers to.
    bird.annotate("retina: proposed site of the radical pair", xy=(0.635, 0.645), xytext=(0.035, 1.04), fontsize=6.5,
                  color=BLUE, ha="left", va="center", annotation_clip=False,
                  arrowprops={"arrowstyle": "-", "color": BLUE, "linewidth": 0.9, "shrinkB": 0, "shrinkA": 1, "relpos": (0.44, 0)})


def _model(fig: Figure) -> None:
    ax = fig.add_axes((0.655, 0.590, 0.340, 0.320))
    ax.set(xlim=(0, 100), ylim=(0, 67))
    ax.set_axis_off()
    ax.add_patch(Ellipse((44, 33), 86, 40, facecolor=BLUE_LIGHT, edgecolor="none"))
    e1, e2 = (27, 27), (66, 27)
    ax.plot(*zip(e1, e2), color=INK, linewidth=1.0, linestyle=(0, (2, 2)))
    ax.text(46.5, 29.5, "singlet pair", fontsize=6.5, color=MUTED, ha="center")
    for name, point in (("$I_1$", (16, 44)), ("$I_2$", (40, 45))):
        ax.plot(*zip(e1, point), color=BLUE, linewidth=1.0)
        ax.add_patch(Circle(point, 4.3, facecolor=BLUE, edgecolor="white", linewidth=0.7, zorder=4))
        ax.text(*point, name, fontsize=6.5, color="white", ha="center", va="center", zorder=5)
    for name, point in (("$S_1$", e1), ("$S_2$", e2)):
        ax.add_patch(Circle(point, 5.6, facecolor=INK, edgecolor="white", linewidth=0.8, zorder=4))
        ax.text(*point, name, fontsize=7.5, color="white", ha="center", va="center", zorder=5)
    origin = np.array((74.0, 46.0))
    ax.plot([74, 74], [46, 64], color=MUTED, linewidth=0.7, linestyle=(0, (2, 2)))
    ax.add_patch(FancyArrowPatch(tuple(origin), (91, 60), arrowstyle="-|>", mutation_scale=9, color=RUST,
                                 linewidth=1.3, shrinkA=0, shrinkB=0))
    ax.add_patch(Arc(tuple(origin), 20, 20, theta1=39.5, theta2=90, color=MUTED, linewidth=0.6))
    ax.text(78.6, 58.6, r"$\theta$", fontsize=7.5, color=MUTED, ha="center", va="center")
    ax.text(93, 61.5, r"$\mathbf{B}$", fontsize=8.5, color=RUST, va="center")
    for x, label in ((24, "singlet product, $k_S$"), (70, "triplet product, $k_T$")):  # both channels act on the pair
        ax.add_patch(FancyArrowPatch((46.5, 25), (x + (6 if x < 46 else -6), 7.5), arrowstyle="-|>", mutation_scale=7,
                                     color=INK, linewidth=0.9, shrinkA=0, shrinkB=0))
        ax.text(x, 3.6, label, fontsize=6.5, color=INK, ha="center", va="center")


def _circuit(fig: Figure) -> None:
    ax = fig.add_axes((0.012, 0.075, 0.440, 0.385))
    ax.set(xlim=(0, 100), ylim=(0, 60))
    ax.set_axis_off()
    y = {"S_1": 50, "S_2": 39, "I_1": 28, "I_2": 17}
    for name, v in y.items():
        ax.text(4, v, f"${name}$", fontsize=8, color=INK if name[0] == "S" else BLUE, ha="center", va="center")
        ax.plot([9, 90 if name[0] == "S" else 74], [v, v], color=MUTED, linewidth=0.8, zorder=1)

    def box(x0: float, x1: float, y0: float, y1: float, text: str, face: str, edge: str) -> None:
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5",
                                    facecolor=face, edgecolor=edge, linewidth=0.9, zorder=2))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, fontsize=6.8, color=INK, ha="center", va="center",
                linespacing=1.25, zorder=3)

    box(14, 31, 34, 55, "prepare\nsinglet", "white", INK)
    box(36, 69, 12, 55, "16 Trotter steps of\n$H(\\theta)$, field at\nangle $\\theta$", BLUE_LIGHT, BLUE)
    box(74, 90, 34, 55, "singlet\nor\ntriplet?", RUST_LIGHT, RUST)
    ax.text(50, 3.5, r"decay weights $k\,e^{-kt}$ applied afterwards  $\rightarrow$  $\Phi_S(\theta)$", fontsize=6.8,
            color=INK, ha="center", va="center")


def _curves(fig: Figure) -> None:
    ax: Axes = fig.add_axes((0.565, 0.118, 0.425, 0.330))
    runs = load_results(RESULTS_ROOT / "phase5" / "phase5.h5")
    good, bad = runs["ibm_kingston__minimal_raw"], runs["ibm_fez__minimal"]
    for run, key, color, marker, ls, label in (
            (good, "phi_ideal", INK, "", "--", "noise-free circuit"),
            (good, "phi_raw", BLUE, "o", "-", "ibm_kingston: pass"),
            (bad, "phi_raw", RUST, "s", "-", "ibm_fez: fail (inverted)")):
        phi = np.asarray(run[key])
        ax.plot(np.asarray(run["theta_deg"]), phi - phi.mean(), color=color, marker=marker, linestyle=ls,
                linewidth=1.3, markersize=3.4, label=label)
    ax.axhline(0, color=RULE, linewidth=0.7, zorder=0)
    ax.grid(False)
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_ylim(-0.062, 0.098)
    ax.set_yticks([-0.05, 0, 0.05])
    ax.tick_params(labelsize=6.5, length=2.5, width=0.6, colors=MUTED)
    ax.set_xlabel(r"field angle $\theta$ (degrees)", fontsize=7, color=INK, labelpad=2)
    ax.set_ylabel(r"$\Phi_S(\theta)$ minus its mean", fontsize=7, color=INK, labelpad=2)
    for side in ("left", "bottom"):
        ax.spines[side].set(color=MUTED, linewidth=0.6)
    ax.legend(fontsize=6.5, loc="upper left", ncol=2, columnspacing=1.2, handlelength=2.0, borderaxespad=0.1)


def overview() -> list[str]:
    with plt.rc_context():
        plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                             "savefig.bbox": None, "savefig.dpi": 400})
        fig = plt.figure(figsize=(W, H))
        _panel(fig, 0.010, 0.955, "a", "Context: the compass of migratory birds")
        _panel(fig, 0.640, 0.955, "b", "Radical-pair model")
        _panel(fig, 0.010, 0.500, "c", "Four-qubit circuit (route 1)")
        _panel(fig, 0.505, 0.500, "d", "Verdict on quantum processors")
        _bird(fig)
        _model(fig)
        _circuit(fig)
        _curves(fig)
        return style.save(fig, "fig0_overview", OUT)
