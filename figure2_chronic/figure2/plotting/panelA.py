"""Panels A-B: clinician-rated and self-report score trajectories."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure2.data_processing.clinical.corrections import apply_clinical_score_overrides
from figure2.data_processing.common import (
    analysis_scope_metadata,
    restrict_analysis_dates,
)

from .common import (
    FONT,
    clean_axis,
    load_config,
    load_key_dates,
    results_dir,
)

CLINICAL_SCORES = ("MADRS", "YMRS")
SELF_REPORT_SCORES = ("PHQ-8", "ASRM")
SCORES = (*CLINICAL_SCORES, *SELF_REPORT_SCORES)
COLORS = {
    "MADRS": "#5B8CCB",
    "YMRS": "#E66101",
    "PHQ-8": "#174A7E",
    "ASRM": "#9C3F00",
}
MARKERS = {"MADRS": "o", "YMRS": "o", "PHQ-8": "s", "ASRM": "D"}
SCORE_BASELINE_PADDING_PT = 1.5


def _load_clinical(
    path: Path, patient_id: str, config: dict | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(path)
    raw, _ = apply_clinical_score_overrides(raw, config or {})
    raw = restrict_analysis_dates(raw, "date", config or {})
    required = {"patient_id", "date", "days_since_dbs_on", "measure", "value"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"{path} is missing {sorted(missing)}")

    data = raw[raw["patient_id"].astype(str).eq(patient_id)].copy()
    measure = data["measure"].astype(str).str.lower()
    data["target"] = np.select(
        [
            measure.eq("madrs")
            | measure.str.contains(r"montgomery.*asberg", regex=True),
            measure.eq("ymrs") | measure.str.contains(r"young.*mania", regex=True),
        ],
        ["MADRS", "YMRS"],
        default=pd.NA,
    )
    data["day"] = pd.to_numeric(data["days_since_dbs_on"], errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    data = data.dropna(subset=["target", "day", "value"])
    return raw, data


def _load_qualtrics(
    path: Path, patient_id: str, config: dict | None = None
) -> pd.DataFrame:
    """Load PHQ-8 and ASRM for the longitudinal panel."""
    raw = pd.read_csv(path)
    raw = restrict_analysis_dates(raw, "date", config or {})
    required = {"patient_id", "days_since_dbs_on", "instrument", "value"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"{path} is missing {sorted(missing)}")

    data = raw[
        raw["patient_id"].astype(str).eq(patient_id)
        & raw["instrument"].astype(str).isin(("PHQ-8", "ASRM"))
    ].copy()
    data["target"] = data["instrument"].astype(str)
    data["day"] = pd.to_numeric(data["days_since_dbs_on"], errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    return data.dropna(subset=["day", "value"])


def _draw_score_panel(
    ax: plt.Axes,
    data: pd.DataFrame,
    targets: tuple[str, ...],
    *,
    y_limits: tuple[float, float],
    y_label: str,
    show_y_labels: bool,
    font_size: float,
) -> None:
    """Draw matched score panels with clearance below zero-valued markers."""
    for target in targets:
        subset = data[data["target"].eq(target)].sort_values("day")
        ax.plot(
            subset["day"],
            subset["value"],
            marker=MARKERS[target],
            markersize=1.8,
            markeredgewidth=0,
            linewidth=0.6,
            linestyle="-",
            color=COLORS[target],
            label=target,
        )

    lower, upper = y_limits
    if lower == 0:
        # Match the reference's small physical gap below the zero-score dots,
        # without changing any data or adding negative score ticks.
        height_pt = ax.get_position().height * ax.figure.get_figheight() * 72
        if height_pt > SCORE_BASELINE_PADDING_PT:
            lower = (
                -upper
                * SCORE_BASELINE_PADDING_PT
                / (height_pt - SCORE_BASELINE_PADDING_PT)
            )
    ax.set_ylim(lower, upper)
    ax.legend(
        frameon=False,
        fontsize=font_size,
        loc="upper right",
        ncol=2,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=0.8,
        labelspacing=0.25,
        borderpad=0.1,
    )

    if show_y_labels:
        ax.set_ylabel(y_label, fontsize=font_size, labelpad=9)
        ax.yaxis.set_label_coords(-0.11, 0.5)
    else:
        ax.tick_params(axis="y", labelleft=False)

    ax.tick_params(axis="x", labelbottom=False)
    clean_axis(ax, font_size)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def draw_panel_a(
    *,
    ax: plt.Axes,
    config_path: str | Path = "config.yaml",
    patient_id: str | None = None,
    show_y_labels: bool = True,
    font_size: float = FONT,
) -> dict[str, Any]:
    """Draw clinician-rated trajectories and return figure metadata."""
    config = load_config(config_path)
    patient_id = patient_id or str(config["patient_id"])
    path = results_dir(config) / "misc" / "clinical" / "clinical_scores.csv"
    raw, clinical = _load_clinical(path, patient_id, config)
    dbs_on, implantation = load_key_dates(raw, patient_id)

    _draw_score_panel(
        ax,
        clinical,
        CLINICAL_SCORES,
        y_limits=(0, 43),
        y_label="Clinician-rated score",
        show_y_labels=show_y_labels,
        font_size=font_size,
    )

    events = [
        (int((implantation - dbs_on).days), "Surgery"),
        (0, "DBS on"),
    ]
    return {
        "data": clinical,
        "dbs_on": dbs_on,
        "implant": implantation,
        "events": events,
        "analysis_scope": analysis_scope_metadata(config),
        "xlim": (
            int(clinical["day"].min()) - 3,
            int(clinical["day"].max()) + 7,
        ),
    }


def draw_self_report_panel(
    *,
    ax: plt.Axes,
    config_path: str | Path = "config.yaml",
    patient_id: str | None = None,
    show_y_labels: bool = True,
    font_size: float = FONT,
) -> dict[str, Any]:
    """Draw PHQ-8 and ASRM trajectories as Figure 2 Panel B."""
    config = load_config(config_path)
    patient_id = patient_id or str(config["patient_id"])
    qualtrics_path = results_dir(config) / "misc" / "qualtrics" / "qualtrics_scores.csv"
    data = _load_qualtrics(qualtrics_path, patient_id, config)

    _draw_score_panel(
        ax,
        data,
        SELF_REPORT_SCORES,
        y_limits=(0, 25),
        y_label="Self-report score",
        show_y_labels=show_y_labels,
        font_size=font_size,
    )

    return {
        "data": data,
        "xlim": (int(data["day"].min()) - 3, int(data["day"].max()) + 7),
    }
