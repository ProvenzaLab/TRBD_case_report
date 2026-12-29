"""Shared plotting utilities for Figure 2."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt

from figure2.data_processing.common import load_config as load_config
from figure2.data_processing.common import load_key_dates as load_key_dates
from figure2.data_processing.common import misc_dir

FONT = 6.0
SMALL_FONT = 5.0
TINY_FONT = 5.0
TITLE_FONT = 7.0
PANEL_FONT = 8.0

mpl.rcParams.update(
    {
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.linewidth": 0.55,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "lines.linewidth": 1.0,
    }
)


def results_dir(config: dict[str, Any]) -> Path:
    """Return the repository results root used by the plotting pipeline."""
    return misc_dir(config)


def clean_axis(ax: plt.Axes, font_size: float = FONT) -> None:
    """Apply the common Figure 2 axis formatting."""
    ax.tick_params(labelsize=font_size, length=2, pad=1)
    for spine in ax.spines.values():
        spine.set_linewidth(0.55)
    ax.grid(False)


def add_vertical_box_label(
    ax: plt.Axes,
    text: str,
    *,
    font_size: float = FONT,
    x: float = -0.18,
) -> None:
    """Add the boxed vertical row label used in Panels B and C."""
    ax.text(
        x,
        0.5,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        rotation=90,
        fontsize=font_size,
        bbox={
            "boxstyle": "round,pad=0.16",
            "facecolor": "0.93",
            "edgecolor": "0.70",
            "linewidth": 0.45,
        },
        clip_on=False,
    )
