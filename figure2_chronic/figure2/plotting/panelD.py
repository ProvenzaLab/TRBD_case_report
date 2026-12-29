"""Panel E: daily neural predictability and phase histogram."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure2.data_processing.associations.run_associations import (
    ASSOCIATION_DIRECTORY,
    BLOCK_MEAN_TEST,
)
from figure2.data_processing.common import (
    response_start_day,
    restrict_analysis_dates,
    selected_hemisphere,
)

from .common import (
    FONT,
    SMALL_FONT,
    clean_axis,
    load_config,
    load_key_dates,
    results_dir,
)

PRE_COLOR = "gold"
POST_COLOR = "0.60"
RESPONSE_COLOR = "#0057B8"
ROLLING_DAYS = 14
ROLLING_MIN_PERIODS = 7
HIST_BINS = 18


def _stars(p_value: float) -> str:
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def _load_daily(
    path: Path, patient_id: str, dbs_on: pd.Timestamp, hemisphere: str = "right"
) -> pd.DataFrame:
    daily = pd.read_csv(path)
    delta_column = f"delta_lfp_{hemisphere}_dayR2"
    required = {"date", delta_column}
    missing = required - set(daily.columns)
    if missing:
        raise ValueError(f"{path} is missing: {sorted(missing)}")
    if "hemisphere" in daily and not daily["hemisphere"].eq(hemisphere).all():
        raise ValueError(
            f"Daily predictability hemisphere does not match {hemisphere}."
        )

    if "patient_id" in daily.columns:
        daily = daily[daily["patient_id"].astype(str).eq(patient_id)].copy()

    daily["date"] = pd.to_datetime(daily["date"], errors="coerce").dt.normalize()
    daily["delta_r2"] = pd.to_numeric(daily[delta_column], errors="coerce")
    daily["day"] = (daily["date"] - dbs_on).dt.days

    data = (
        daily.dropna(subset=["date", "day", "delta_r2"])
        .groupby(["date", "day"], as_index=False)["delta_r2"]
        .mean()
        .sort_values("day")
    )
    if data.empty:
        raise ValueError(f"No daily delta-R² data found for {patient_id}.")
    return data


def _groups(data: pd.DataFrame, response_day: int) -> dict[str, dict[str, Any]]:
    return {
        "pre": {"mask": data["day"] < 0, "label": "Pre-DBS", "color": PRE_COLOR},
        "post": {
            "mask": data["day"].between(0, response_day - 1),
            "label": "Pre-response",
            "color": POST_COLOR,
        },
        "response": {
            "mask": data["day"] >= response_day,
            "label": "Response",
            "color": RESPONSE_COLOR,
        },
    }


def _plot_histogram(
    ax: plt.Axes,
    data: pd.DataFrame,
    groups: dict[str, dict[str, Any]],
    y_limits: tuple[float, float],
    font_size: float,
    label_font_size: float,
    statistics: dict[str, Any],
) -> dict[str, Any]:
    """Draw independently normalized mirrored pre/response histograms."""
    shown = {"pre": groups["pre"], "response": groups["response"]}
    bins = np.linspace(*y_limits, HIST_BINS + 1)
    centers = (bins[:-1] + bins[1:]) / 2

    for key, meta in shown.items():
        counts, _ = np.histogram(data.loc[meta["mask"], "delta_r2"].dropna(), bins=bins)
        scaled = counts / counts.max() if counts.max() else counts.astype(float)
        ax.barh(
            centers,
            (-1 if key == "pre" else 1) * scaled,
            height=np.diff(bins) * 0.92,
            color=meta["color"],
            edgecolor="none",
        )

    pre = data.loc[shown["pre"]["mask"], "delta_r2"].dropna()
    response = data.loc[shown["response"]["mask"], "delta_r2"].dropna()
    if (int(statistics["pre_n"]), int(statistics["response_n"])) != (
        len(pre),
        len(response),
    ):
        raise ValueError(
            "Histogram counts differ from saved statistics; rerun associations."
        )
    adjusted_p = float(statistics["adjusted_p_value"])
    if np.isfinite(adjusted_p):
        annotation = _stars(adjusted_p) if adjusted_p < 0.05 else "n.s."
        if annotation:
            ax.annotate(
                annotation,
                xy=(0.5, 1.015),
                xycoords="axes fraction",
                xytext=(0, 1.25),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=font_size,
                fontweight="bold" if adjusted_p < 0.05 else "normal",
                annotation_clip=False,
            )

    ax.axvline(0, color="0.70", lw=0.45)
    ax.set(xlim=(-1.05, 1.05), ylim=y_limits, yticks=[])
    ax.set_xticks([-0.5, 0.5], ["Pre", "Resp."])
    tick_labels = ax.get_xticklabels()
    tick_labels[0].set_ha("right")
    tick_labels[1].set_ha("left")
    ax.tick_params(
        axis="x",
        length=1.5,
        pad=1,
        labelsize=label_font_size,
        rotation=0,
    )
    for spine in ("left", "right", "top"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.4)
    ax.grid(False)
    return {
        "pre_n": int(len(pre)),
        "response_n": int(len(response)),
        "pre_mean_observed": float(pre.mean()),
        "pre_sd_observed": float(pre.std(ddof=1)),
        "response_mean_observed": float(response.mean()),
        "response_sd_observed": float(response.std(ddof=1)),
        "p_value": float(statistics["p_value"]),
        "adjusted_p_value": adjusted_p,
        "correction_scope": statistics.get("correction_scope"),
        "correction_method": statistics.get("correction_method"),
        "correction_n_tests": statistics.get("correction_n_tests"),
        "test": statistics.get("test", BLOCK_MEAN_TEST),
        "block_days": statistics.get("block_days", 7),
        "n_permutations": statistics.get("n_permutations", 10000),
        "permutation_status": statistics.get("permutation_status", "unavailable"),
        "mean_difference_observed": statistics.get("mean_difference_observed", np.nan),
    }


def draw_panel_d(
    *,
    ax: plt.Axes,
    histogram_ax: plt.Axes,
    config_path: str | Path = "config.yaml",
    patient_id: str | None = None,
    show_y_labels: bool = True,
    font_size: float = FONT,
    small_font_size: float = SMALL_FONT,
) -> dict[str, Any]:
    """Draw daily delta-R², rolling mean, and epoch histogram."""
    config = load_config(config_path)
    hemisphere = selected_hemisphere(config)
    patient_id = patient_id or str(config["patient_id"])
    results = results_dir(config)

    clinical = pd.read_csv(results / "misc" / "clinical" / "clinical_scores.csv")
    dbs_on, _ = load_key_dates(clinical, patient_id)
    data = _load_daily(
        results / "misc" / "neural" / "daily_predictability.csv",
        patient_id,
        dbs_on,
        hemisphere,
    )
    data = restrict_analysis_dates(data, "date", config)
    directory = results / "misc" / "associations" / ASSOCIATION_DIRECTORY
    statistics_path = directory / "pre_post_statistics.csv"
    statistics = pd.read_csv(statistics_path)
    if len(statistics) != 1 or not statistics["hemisphere"].eq(hemisphere).all():
        raise ValueError(
            "Pre/post statistics must contain the selected hemisphere only."
        )
    if "test" not in statistics or not statistics["test"].eq(BLOCK_MEAN_TEST).all():
        raise ValueError(
            "Pre/post statistics are not a supported saved comparison; "
            "rerun associations for this hemisphere before plotting."
        )
    response_day = response_start_day(config)
    groups = _groups(data, response_day)
    if int(statistics.iloc[0].response_start_day) != response_day:
        raise ValueError("Saved response boundary is outdated; rerun associations.")

    for meta in groups.values():
        subset = data.loc[meta["mask"]]
        ax.scatter(
            subset["day"],
            subset["delta_r2"],
            s=6.5,
            color=meta["color"],
            linewidths=0,
            label=meta["label"],
        )

    complete_days = range(int(data["day"].min()), int(data["day"].max()) + 1)
    rolling = (
        data.set_index("day")["delta_r2"]
        .reindex(complete_days)
        .rolling(ROLLING_DAYS, min_periods=ROLLING_MIN_PERIODS)
        .mean()
    )
    ax.plot(rolling.index, rolling, color="black", lw=0.9)
    legend = ax.legend(
        loc="best",
        ncol=1,
        fontsize=small_font_size,
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=1,
        fancybox=False,
        borderpad=0.4,
        labelspacing=0.4,
        handlelength=0.7,
        handletextpad=0.35,
        columnspacing=0.7,
        borderaxespad=0.7,
    )
    legend.get_frame().set_linewidth(0.35)

    y_limits = ax.get_ylim()
    histogram_statistics = _plot_histogram(
        histogram_ax,
        data,
        groups,
        y_limits,
        font_size,
        small_font_size,
        statistics.iloc[0].to_dict(),
    )

    ax.set_xlabel("Days from DBS on", fontsize=font_size, labelpad=1)
    if show_y_labels:
        ax.set_ylabel("Neural Predictability (ΔR²)", fontsize=font_size, labelpad=7)
        ax.yaxis.set_label_coords(-0.11, 0.5)
    clean_axis(ax, font_size)

    return {
        "data": data,
        "hemisphere": hemisphere,
        "response_start_date": (dbs_on + pd.Timedelta(days=response_day))
        .date()
        .isoformat(),
        "response_start_day": response_day,
        "groups": groups,
        "histogram_statistics": histogram_statistics,
        "xlim": (float(data["day"].min()), float(data["day"].max())),
    }
