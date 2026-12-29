"""Panel F: saved score–ΔR² regression and wearable associations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter

from figure2.data_processing.associations.run_associations import (
    ASSOCIATION_DIRECTORY,
    BLOCK_SPEARMAN_TEST,
)
from figure2.data_processing.common import selected_hemisphere

from .common import (
    FONT,
    SMALL_FONT,
    TINY_FONT,
    clean_axis,
    load_config,
    results_dir,
)

ASSOCIATION_WINDOW = ASSOCIATION_DIRECTORY
Mode = Literal["primary", "full"]
SCORE_TARGETS = ("MADRS", "YMRS", "PHQ-8", "ASRM")
CLINICAL_TARGETS = ("MADRS", "YMRS")
TARGETS = (*SCORE_TARGETS, "R²")
CIRCADIAN_LABELS = {
    "circadian_RA": "amplitude (RA)",
    "circadian_IS": "stability (IS)",
    "circadian_IV": "variability (IV)",
}


def _num(values: pd.Series) -> pd.Series:
    """Convert a Series to numeric values, coercing invalid entries to NaN."""
    return pd.to_numeric(values, errors="coerce")


def _stars(p_value: float) -> str:
    """Return the conventional significance marker for a p-value."""
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def _filter_optional_patient_column(
    table: pd.DataFrame,
    *,
    patient_id: str | None,
    path: Path,
) -> pd.DataFrame:
    """Validate the participant identity when a saved table includes it."""
    if "patient" not in table.columns:
        return table

    table = table.copy()
    table["patient"] = table["patient"].astype(str)

    if patient_id is None:
        patient_count = table["patient"].nunique(dropna=True)
        if patient_count > 1:
            raise ValueError(
                f"{path} contains multiple patients but no patient_id was provided."
            )
        return table

    filtered = table[table["patient"].eq(str(patient_id))].copy()
    if filtered.empty:
        raise ValueError(f"{path} contains no rows for patient_id={patient_id!r}.")
    return filtered


def _load_inputs(
    directory: Path,
    mode: Mode,
    patient_id: str | None = None,
    hemisphere: str = "right",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and validate the saved inputs required by Panel F."""
    paths = {
        "statistics": directory / f"associations_{mode}.csv",
        "manifest": directory / f"features_{mode}.csv",
        "pairs": directory / "score_delta_r2_pairs.csv",
    }

    missing = [path for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing Panel E inputs:\n"
            + "\n".join(f"  {path}" for path in missing)
            + "\nRun: python run.py associations"
        )

    statistics = pd.read_csv(paths["statistics"])
    manifest = pd.read_csv(paths["manifest"])
    pairs = pd.read_csv(paths["pairs"])
    for table in (statistics, pairs):
        if "hemisphere" in table and not table["hemisphere"].eq(hemisphere).all():
            raise ValueError(
                f"Association data hemisphere does not match {hemisphere}."
            )

    requirements = {
        "statistics": {
            "target",
            "variable",
            "spearman_rho",
            "p_value",
            "adjusted_p_value",
            "test",
        },
        "manifest": {
            "feature_order",
            "variable",
            "display_label",
            "category",
        },
        "pairs": {
            "target",
            "target_value",
            "delta_r2_window_mean",
        },
    }

    tables = {
        "statistics": statistics,
        "manifest": manifest,
        "pairs": pairs,
    }

    for name, table in tables.items():
        absent = requirements[name] - set(table.columns)
        if absent:
            raise ValueError(
                f"{paths[name]} is missing required columns: {sorted(absent)}"
            )

    if (
        statistics["test"].nunique() != 1
        or not statistics["test"].eq(BLOCK_SPEARMAN_TEST).all()
    ):
        raise ValueError(
            "Association p values are mixed or not current permutation results; "
            "rerun associations for this hemisphere before plotting."
        )

    # Association tables and paired observations are local-only outputs.
    statistics = _filter_optional_patient_column(
        statistics,
        patient_id=patient_id,
        path=paths["statistics"],
    )
    pairs = _filter_optional_patient_column(
        pairs,
        patient_id=patient_id,
        path=paths["pairs"],
    )

    numeric_statistics = [
        column
        for column in (
            "spearman_rho",
            "p_value",
            "adjusted_p_value",
            "n_pairs",
        )
        if column in statistics.columns
    ]
    statistics[numeric_statistics] = statistics[numeric_statistics].apply(_num)

    pair_columns = ["target_value", "delta_r2_window_mean"]
    pairs[pair_columns] = pairs[pair_columns].apply(_num)

    manifest["feature_order"] = _num(manifest["feature_order"])
    manifest["variable"] = manifest["variable"].astype(str)
    manifest = manifest.sort_values("feature_order").reset_index(drop=True)

    return statistics, manifest, pairs


def _association_matrices(
    statistics: pd.DataFrame,
    manifest: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    list[str],
    list[tuple[int, int, str]],
]:
    """Build ordered association matrices and category spans."""
    features = manifest["variable"].tolist()
    behavior = statistics[
        statistics["target"].isin(TARGETS) & statistics["variable"].isin(features)
    ]

    rho = behavior.pivot(
        index="target",
        columns="variable",
        values="spearman_rho",
    ).reindex(index=TARGETS, columns=features)
    adjusted_p = behavior.pivot(
        index="target",
        columns="variable",
        values="adjusted_p_value",
    ).reindex(index=TARGETS, columns=features)

    categories = manifest["category"].astype(str).tolist()
    spans: list[tuple[int, int, str]] = []

    start = 0
    for index in range(1, len(categories) + 1):
        if index == len(categories) or categories[index] != categories[start]:
            spans.append((start, index - 1, categories[start]))
            start = index

    return rho, adjusted_p, features, spans


def _plot_regression(
    ax: plt.Axes,
    pairs: pd.DataFrame,
    statistics: pd.DataFrame,
    font_size: float,
) -> None:
    """Plot the saved MADRS-versus-windowed-ΔR² association."""
    madrs_pairs = pairs[pairs["target"].eq("MADRS")].dropna(
        subset=["target_value", "delta_r2_window_mean"]
    )

    result = statistics[
        statistics["target"].eq("MADRS") & statistics["variable"].eq("delta_r2")
    ]
    if len(result) != 1:
        raise ValueError("Expected one saved MADRS-versus-windowed-ΔR² statistics row.")

    rho = float(result.iloc[0]["spearman_rho"])
    p_value = float(result.iloc[0]["adjusted_p_value"])

    x = madrs_pairs["target_value"].to_numpy(float)
    y = madrs_pairs["delta_r2_window_mean"].to_numpy(float)

    ax.scatter(
        x,
        y,
        s=9,
        color="0.25",
        linewidths=0,
    )

    if len(x) >= 2 and len(np.unique(x)) >= 2:
        slope, intercept = np.polyfit(x, y, 1)
        line_x = np.linspace(x.min(), x.max(), 100)
        ax.plot(
            line_x,
            slope * line_x + intercept,
            color="black",
            lw=0.7,
        )

    statistic = f"ρ={rho:.2f}{_stars(p_value)}" if np.isfinite(rho) else "ρ=NA"

    ax.set_title(
        f"MADRS vs ΔR²\n{statistic}",
        fontsize=font_size - 0.5,
        pad=2,
    )
    ax.set_xlabel("MADRS", fontsize=font_size, labelpad=1)
    ax.set_ylabel("Mean ΔR²", fontsize=font_size, labelpad=1)
    ax.set_box_aspect(1)
    clean_axis(ax, font_size)


def _plot_heatmap(
    ax: plt.Axes,
    cax: plt.Axes | None,
    rho: pd.DataFrame,
    adjusted_p: pd.DataFrame,
    manifest: pd.DataFrame,
    features: list[str],
    spans: list[tuple[int, int, str]],
    font_size: float,
    small_font_size: float,
    tiny_font_size: float,
) -> None:
    """Plot the ordered behavioral association heatmap."""
    image = ax.imshow(
        rho.to_numpy(float),
        vmin=-1,
        vmax=1,
        cmap="coolwarm",
        aspect="auto",
        interpolation="nearest",
    )

    labels = manifest.set_index("variable")["display_label"].to_dict()
    labels.update(CIRCADIAN_LABELS)

    ax.set_xticks(np.arange(len(features)))
    ax.set_xticklabels(
        [labels.get(feature, feature) for feature in features],
        rotation=65,
        ha="right",
        rotation_mode="anchor",
        fontsize=tiny_font_size,
    )
    ax.set_yticks(np.arange(len(TARGETS)))
    ax.set_yticklabels(TARGETS, fontsize=font_size)

    ax.set_xticks(
        np.arange(-0.5, len(features), 1),
        minor=True,
    )
    ax.set_yticks(
        np.arange(-0.5, len(TARGETS), 1),
        minor=True,
    )
    ax.tick_params(
        which="minor",
        bottom=False,
        left=False,
    )

    for row, column in np.ndindex(adjusted_p.shape):
        stars = _stars(adjusted_p.iat[row, column])
        if stars:
            ax.text(
                column,
                row,
                stars,
                ha="center",
                va="center",
                fontsize=small_font_size,
                fontweight="bold",
            )

    for start, end, label in spans:
        ax.axvline(start - 0.5, color="black", lw=0.7)
        ax.axvline(end + 0.5, color="black", lw=0.7)
        ax.text(
            (start + end) / 2,
            1.04,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=small_font_size,
            clip_on=False,
        )

    for boundary in (
        len(CLINICAL_TARGETS) - 0.5,
        len(SCORE_TARGETS) - 0.5,
    ):
        ax.axhline(boundary, color="black", lw=0.7)
    clean_axis(ax, font_size)

    if cax is not None:
        colorbar = ax.figure.colorbar(
            image,
            cax=cax,
            ticks=[-1, 0, 1],
        )
        colorbar.set_label(
            "Spearman ρ",
            rotation=270,
            labelpad=7,
            fontsize=font_size,
        )
        colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
        colorbar.ax.tick_params(
            labelsize=small_font_size,
            length=1.5,
        )


def panel_f_correlations(payload: dict[str, Any]) -> pd.DataFrame:
    """Export exactly the displayed heatmap cells and MADRS scatter result.

    Read finalized statistics, retaining full precision and correction scopes;
    do not recompute tests or adjust the displayed subset separately.
    """
    statistics = payload["statistics"].set_index(["target", "variable"])
    manifest = payload["manifest"].set_index("variable")
    tests = [("Scatter", "MADRS", "delta_r2")]
    tests.extend(
        ("Heatmap", target, feature)
        for target in TARGETS
        for feature in payload["features"]
    )
    rows = []
    for component, target, variable in tests:
        source = statistics.loc[(target, variable)]
        if not isinstance(source, pd.Series):
            raise ValueError(f"Duplicate Panel F result: {target}/{variable}")
        label = (
            "Mean ΔR²"
            if variable == "delta_r2"
            else CIRCADIAN_LABELS.get(variable, manifest.loc[variable, "display_label"])
        )
        rows.append(
            {
                "hemisphere": payload["hemisphere"],
                "component": component,
                "outcome": "ΔR²" if target == "R²" else target,
                "feature": label,
                "n_pairs": source["n_pairs"],
                "spearman_rho": source["spearman_rho"],
                "p_value": source["p_value"],
                "fdr_adjusted_p_value": source["adjusted_p_value"],
                "figure_marker": _stars(float(source["adjusted_p_value"])),
                "correction_scope": source["correction_scope"],
                "correction_n_tests": source["correction_n_tests"],
                "target": target,
                "variable": variable,
            }
        )
    return pd.DataFrame(rows)


def draw_panel_e(
    *,
    regression_ax: plt.Axes,
    heatmap_ax: plt.Axes,
    colorbar_ax: plt.Axes | None,
    config_path: str | Path = "config.yaml",
    patient_id: str | None = None,
    mode: Mode = "primary",
    font_size: float = FONT,
    small_font_size: float = SMALL_FONT,
    tiny_font_size: float = TINY_FONT,
) -> dict[str, Any]:
    """Draw Panel F exclusively from saved association outputs."""
    config = load_config(config_path)
    hemisphere = selected_hemisphere(config)
    directory = results_dir(config) / "misc" / "associations" / ASSOCIATION_WINDOW

    # Only paired observations carry participant identifiers in current outputs.
    statistics, manifest, pairs = _load_inputs(
        directory,
        mode,
        patient_id=patient_id,
        hemisphere=hemisphere,
    )
    rho, adjusted_p, features, spans = _association_matrices(
        statistics,
        manifest,
    )

    _plot_regression(
        regression_ax,
        pairs,
        statistics,
        font_size,
    )
    _plot_heatmap(
        heatmap_ax,
        colorbar_ax,
        rho,
        adjusted_p,
        manifest,
        features,
        spans,
        font_size,
        small_font_size,
        tiny_font_size,
    )

    return {
        "mode": mode,
        "hemisphere": hemisphere,
        "statistics": statistics,
        "manifest": manifest,
        "score_delta_r2_pairs": pairs,
        "rho": rho,
        "adjusted_p_value": adjusted_p,
        "features": features,
        "spans": spans,
    }
