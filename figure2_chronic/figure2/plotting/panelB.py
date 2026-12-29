"""Panel B: Oura MET heatmap."""

from __future__ import annotations

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[3]))
from publication_private_config import resolve as _private_text

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure2.data_processing.common import analysis_end_date, load_study_dates

from .common import (
    FONT,
    SMALL_FONT,
    add_vertical_box_label,
    clean_axis,
    load_config,
    results_dir,
)

BIN_MINUTES = 1
VMIN, VMAX = 0.9, 2.0


def _load_matrix(path: Path, patient_id: str) -> pd.DataFrame:
    matrix = pd.read_parquet(path)
    if {"patient_id", "Date", "tod_bin", "met"}.issubset(matrix.columns):
        matrix = matrix[matrix["patient_id"].astype(str).eq(patient_id)].pivot_table(
            index="tod_bin",
            columns="Date",
            values="met",
            aggfunc="mean",
        )
    matrix.columns = pd.Index(pd.to_numeric(matrix.columns, errors="raise").astype(int))
    matrix = matrix.sort_index(axis=1)
    if matrix.empty:
        raise ValueError(f"No MET data found for {patient_id} in {path}")
    return matrix


def draw_panel_b(
    *,
    ax: plt.Axes,
    cax: plt.Axes | None,
    config_path: str | Path = "config.yaml",
    patient_id: str | None = None,
    show_y_labels: bool = True,
    font_size: float = FONT,
    small_font_size: float = SMALL_FONT,
) -> dict[str, Any]:
    """Draw the time-of-day MET heatmap."""
    config = load_config(config_path)
    patient_id = patient_id or str(config["patient_id"])
    matrix = _load_matrix(
        results_dir(config) / "misc" / "oura" / "met_matrix.parquet",
        patient_id,
    )
    end = analysis_end_date(config)
    if end is not None:
        _, dbs_on = load_study_dates(config, patient_id)
        matrix = matrix.loc[:, matrix.columns <= (end - dbs_on).days]

    days = matrix.columns.to_numpy(int)
    image = ax.imshow(
        np.clip(matrix.to_numpy(float), VMIN, VMAX),
        extent=[days.min() - 0.5, days.max() + 0.5, len(matrix), 0],
        aspect="auto",
        interpolation="nearest",
        cmap="viridis",
        vmin=VMIN,
        vmax=VMAX,
    )
    image.set_rasterized(True)

    ticks = [0, 12 * 60 // BIN_MINUTES, 24 * 60 // BIN_MINUTES]
    ax.set_yticks(ticks)
    ax.set_yticklabels([_private_text("{{PRIVATE_VALUE_015}}"), _private_text("{{PRIVATE_VALUE_016}}"), _private_text("{{PRIVATE_VALUE_017}}")] if show_y_labels else [])

    if show_y_labels:
        ax.set_ylabel("Time of day", fontsize=font_size, labelpad=5)
        ax.yaxis.set_label_coords(-0.11, 0.5)
        add_vertical_box_label(
            ax,
            "Metabolic Equivalents (METs)",
            font_size=font_size,
            x=-0.18,
        )

    ax.tick_params(axis="x", labelbottom=False)
    clean_axis(ax, font_size)

    if cax is not None:
        colorbar = ax.figure.colorbar(image, cax=cax)
        colorbar.set_label("METs", rotation=90, labelpad=6, fontsize=font_size)
        colorbar.ax.tick_params(labelsize=small_font_size, length=1.5)

    return {"matrix": matrix, "image": image, "xlim": (days.min(), days.max())}
