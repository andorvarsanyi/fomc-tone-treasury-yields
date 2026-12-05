"""One consistent chart style for every figure in the repo and the paper.

Colour rules used throughout:
* categorical colours are assigned in a fixed order and follow the entity
  (e.g. "deep learning" is always aqua), never the rank;
* sequential data (heatmaps) use one blue ramp, light -> dark;
* signed data (hawkish vs dovish) use the blue <-> red diverging pair with a
  grey midpoint;
* the palette was checked with a colour-vision-deficiency validator; because
  some colours are below 3:1 contrast on white, bars carry direct value labels.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from . import config

# Fixed categorical order (validated: adjacent and all-pairs for first three).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
NEUTRAL = "#9c9c9c"   # used only for reference lines / "no signal" items

# Colours that carry meaning across all figures.
FAMILY_COLORS = {"Dictionary": BLUE, "Classic ML": ORANGE,
                 "Deep learning": AQUA, "Published transformer (not re-run)": YELLOW, "Ensemble": MAGENTA}
CLASS_COLORS = {"dovish": BLUE, "hawkish": RED, "neutral": NEUTRAL}

# Sequential (one hue) and diverging (two hues + grey midpoint) colour maps.
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0e3d7e", "#338ced", "#efefef", "#f07a7a", "#a51d1e"])


def set_style() -> None:
    """Apply the project style: thin marks, recessive grid and axes."""
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 20,
        "axes.labelsize": 10, "axes.labelcolor": INK2,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 2.0, "lines.markersize": 6,
        "axes.prop_cycle": mpl.cycler(color=[BLUE, ORANGE, AQUA, YELLOW,
                                             MAGENTA, GREEN, VIOLET, RED]),
    })


def save(fig: plt.Figure, name: str) -> None:
    """Save a figure as PNG into figures/ (used by README and paper)."""
    fig.savefig(config.FIGURES / f"{name}.png")


def shade_periods(ax: plt.Axes, periods, color: str = "#efefef", label: str | None = None) -> None:
    """Grey vertical bands, e.g. NBER recessions or zero-lower-bound periods."""
    for i, (a, b) in enumerate(periods):
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=color, lw=0, zorder=0,
                   label=label if i == 0 else None)


def subtitle(ax: plt.Axes, text: str) -> None:
    """Small grey line under the bold title, used for units and sources."""
    ax.text(0, 1.01, text, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
