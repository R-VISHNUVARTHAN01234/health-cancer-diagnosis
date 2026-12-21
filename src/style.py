"""Shared chart style.

Palette: blue / orange / aqua / yellow are the first four slots of a colour-blind-safe
categorical palette (adjacent pairs validated for colour-vision deficiency). The two
class colours are used for the two classes in every chart:
    benign = blue, malignant = orange.
Marks are thin, gridlines recessive, and the series are also told apart by direct
labels, line styles or legends - never by colour alone.
"""
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
BENIGN, MALIGNANT = BLUE, ORANGE

INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

# sequential blue ramp (light -> dark) for magnitude
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK2,
            "text.color": INK,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2,
            "lines.markersize": 6,
        }
    )


def finish(fig, name: str, title: str, subtitle: str = "") -> None:
    """Add a left-aligned title (+ optional subtitle) and save to figures/<name>.png."""
    FIG_DIR.mkdir(exist_ok=True)
    top = 0.86 if subtitle else 0.92
    fig.tight_layout(rect=[0, 0, 1, top])
    fig.text(0.01, 0.985, title, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.01, 0.985 - 0.055 * (4.0 / fig.get_figheight()) * 1.6, subtitle,
                 ha="left", va="top", fontsize=9.5, color=INK2)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def drop_grid(ax, axis="x") -> None:
    ax.grid(False, axis=axis)
