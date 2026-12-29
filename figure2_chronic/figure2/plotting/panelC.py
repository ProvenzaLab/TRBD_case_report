"""Panel C: 9 Hz neural-power heatmap."""

from __future__ import annotations

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[3]))
from publication_private_config import resolve as _private_text

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from figure2.data_processing.common import restrict_analysis_dates, selected_hemisphere

from .common import (
    FONT,
    SMALL_FONT,
    add_vertical_box_label,
    clean_axis,
    load_config,
    load_key_dates,
    results_dir,
)

VMIN, VMAX = -1.0, 7.0
BIN_MINUTES = 10
MATCH_TOLERANCE_MINUTES = 6


def _build_matrix(
    timeseries: pd.DataFrame, dbs_on: pd.Timestamp, hemisphere: str = "right"
) -> pd.DataFrame:
    """Display the processed values; plotting never fills additional gaps."""
    value_column = f"lfp_{hemisphere}_z"
    required = {"timestamp_local", value_column}
    missing = required - set(timeseries.columns)
    if missing:
        raise ValueError(f"Neural timeseries is missing: {sorted(missing)}")

    if "hemisphere" in timeseries and not timeseries["hemisphere"].eq(hemisphere).all():
        raise ValueError(f"Neural timeseries hemisphere does not match {hemisphere}.")
    data = timeseries.loc[:, ["timestamp_local", value_column]].copy()
    data["timestamp_local"] = pd.to_datetime(data["timestamp_local"], errors="coerce")
    # Parquet readers may preserve microsecond resolution while date_range uses
    # nanoseconds. merge_asof requires identical datetime units.
    data["timestamp_local"] = data["timestamp_local"].astype("datetime64[ns]")
    data[value_column] = pd.to_numeric(data[value_column], errors="coerce")
    data = (
        data.dropna()
        .sort_values("timestamp_local")
        .drop_duplicates("timestamp_local", keep="last")
    )
    if data.empty:
        return pd.DataFrame()

    data["date"] = data["timestamp_local"].dt.normalize()
    data["day"] = (data["date"] - dbs_on).dt.days.astype(int)

    bins_per_day = 24 * 60 // BIN_MINUTES
    tolerance = pd.Timedelta(minutes=MATCH_TOLERANCE_MINUTES)
    columns: list[pd.Series] = []

    for day, group in data.groupby("day", sort=True):
        date = group["date"].iloc[0]
        grid = pd.DataFrame(
            {
                "grid_time": pd.date_range(
                    date, periods=bins_per_day, freq=f"{BIN_MINUTES}min"
                ).astype("datetime64[ns]")
            }
        )
        matched = pd.merge_asof(
            grid,
            group[["timestamp_local", value_column]],
            left_on="grid_time",
            right_on="timestamp_local",
            direction="nearest",
            tolerance=tolerance,
        )
        values = matched[value_column]
        columns.append(pd.Series(values.to_numpy(float), name=int(day)))

    matrix = pd.concat(columns, axis=1).sort_index(axis=1)
    return matrix.reindex(
        columns=range(int(matrix.columns.min()), int(matrix.columns.max()) + 1)
    )


def draw_panel_c(
    *,
    ax: plt.Axes,
    cax: plt.Axes | None,
    config_path: str | Path = "config.yaml",
    patient_id: str | None = None,
    show_y_labels: bool = True,
    font_size: float = FONT,
    small_font_size: float = SMALL_FONT,
) -> dict[str, Any]:
    """Draw the time-of-day neural-power heatmap."""
    config = load_config(config_path)
    hemisphere = selected_hemisphere(config)
    patient_id = patient_id or str(config["patient_id"])
    results = results_dir(config)

    clinical = pd.read_csv(results / "misc" / "clinical" / "clinical_scores.csv")
    dbs_on, _ = load_key_dates(clinical, patient_id)

    timeseries = pd.read_parquet(results / "misc" / "neural" / "lfp_timeseries.parquet")
    timeseries = restrict_analysis_dates(timeseries, "timestamp_local", config)
    if "patient_id" in timeseries.columns:
        timeseries = timeseries[timeseries["patient_id"].astype(str).eq(patient_id)]

    matrix = _build_matrix(timeseries, dbs_on, hemisphere)
    if matrix.empty:
        raise ValueError(f"No neural data found for {patient_id}.")

    days = matrix.columns.to_numpy(int)
    image = ax.imshow(
        matrix.to_numpy(float),
        extent=[days.min() - 0.5, days.max() + 0.5, len(matrix), 0],
        aspect="auto",
        interpolation="nearest",
        cmap="turbo",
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
            ax, "9 Hz Power (z-scored)", font_size=font_size, x=-0.18
        )

    ax.tick_params(axis="x", labelbottom=False)
    clean_axis(ax, font_size)

    if cax is not None:
        colorbar = ax.figure.colorbar(image, cax=cax)
        colorbar.set_label(
            "9 Hz Power (z-scored)",
            rotation=90,
            labelpad=7,
            fontsize=font_size,
        )
        colorbar.ax.tick_params(labelsize=small_font_size, length=1.5)

    return {
        "matrix": matrix,
        "image": image,
        "xlim": (days.min(), days.max()),
        "hemisphere": hemisphere,
    }
