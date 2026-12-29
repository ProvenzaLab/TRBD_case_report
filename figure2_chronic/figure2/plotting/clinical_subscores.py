"""Supplement: two stacked clinical item trajectories, matching Panel A."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

from figure2.data_processing.clinical.subscores import (
    SCALES,
    argument_parser,
    output_dir,
    prepare_subscores,
)

from .common import clean_axis, load_config
from .full_figure import _save_rgb_tiff
from .illustrator import export_illustrator
from .panelA import SCORE_BASELINE_PADDING_PT

# Fixed categorical colors with hue/lightness separation and white-background
# contrast, indexed by source item order (not severity). Item 10 is charcoal.
ITEM_COLORS = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#D959E6",
    "#930060",
    "#A88900",
    "#5306B9",
    "#005360",
    "#D20046",
    "#202020",
    "#8C5624",
)


def build_figure(items: pd.DataFrame, metadata: dict) -> plt.Figure:
    """Plot raw item scores, keeping missing values and repeated visits intact."""
    figure, axes = plt.subplots(2, 1, figsize=(7.09, 4.6), sharex=True)
    figure.subplots_adjust(left=0.085, right=0.715, bottom=0.12, top=0.91, hspace=0.48)
    observed_days = items.loc[items["value"].notna(), "days_since_dbs_on"]
    left = min(float(observed_days.min()) - 3, -3)
    right = float(observed_days.max()) + 7
    if metadata["analysis_end_date"]:
        right = (
            pd.Timestamp(metadata["analysis_end_date"])
            - pd.Timestamp(metadata["dbs_on"])
        ).days + 0.5
    for letter, scale, axis in zip("ab", SCALES, axes, strict=True):
        data = items.loc[items["measure"].eq(scale)]
        names = metadata["items"][scale]
        if len(names) > len(ITEM_COLORS):
            plt.close(figure)
            raise ValueError(
                f"{scale}: found {len(names)} items; palette supports 11. "
                "Check extraction labels."
            )
        for name, color in zip(names, ITEM_COLORS, strict=False):
            values = data.loc[data["item"].eq(name)].sort_values(
                ["days_since_dbs_on", "source_column"]
            )
            axis.plot(
                values["days_since_dbs_on"],
                values["value"],
                color=color,
                linewidth=0.6,
                marker="o",
                markersize=2,
                markeredgewidth=0,
                label=textwrap.fill(name, width=31),
            )
        upper = 6.4 if scale == "MADRS" else 8.5
        height_pt = axis.get_position().height * figure.get_figheight() * 72
        lower = (
            -upper * SCORE_BASELINE_PADDING_PT / (height_pt - SCORE_BASELINE_PADDING_PT)
        )
        axis.set_ylim(lower, upper)
        axis.set_xlim(left, right)
        axis.set_yticks([0, 2, 4, 6] if scale == "MADRS" else [0, 2, 4, 6, 8])
        axis.set_ylabel(f"{scale} item score", fontsize=7, labelpad=7)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        clean_axis(axis, 7)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        for day in (0, metadata["response_start_day"]):
            axis.axvline(day, color="0.6", linestyle="--", linewidth=0.55, zorder=0)
        axis.legend(
            loc="center left",
            bbox_to_anchor=(1.035, 0.5),
            frameon=False,
            fontsize=6.5,
            handlelength=1.6,
            handletextpad=0.6,
            labelspacing=0.45,
            borderaxespad=0,
        )
        axis.text(
            -0.115,
            1.04,
            letter,
            transform=axis.transAxes,
            fontsize=9,
            fontweight="bold",
            va="bottom",
        )
    for day, label in ((0, "DBS on"), (metadata["response_start_day"], "Response")):
        axes[0].text(
            day,
            1.055,
            label,
            transform=axes[0].get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=7,
            color="0.35",
        )
    axes[1].set_xlabel("Days relative to DBS activation", fontsize=7, labelpad=5)
    return figure


def plot_subscores(
    config_path: str | Path = "config.yaml",
    *,
    workbook_path: str | Path | None = None,
    from_cache: bool = False,
    export_ai: bool = False,
) -> dict:
    items, metadata = prepare_subscores(
        config_path, workbook_path=workbook_path, from_cache=from_cache
    )
    figure = build_figure(items, metadata)
    destination = output_dir(load_config(config_path))
    stem = destination / "clinical_subscores"
    try:
        figure.savefig(
            stem.with_suffix(".pdf"),
            metadata={"Title": "Longitudinal clinical item scores"},
        )
        figure.savefig(
            stem.with_suffix(".svg"),
            metadata={"Title": "Longitudinal clinical item scores"},
        )
        _save_rgb_tiff(figure, stem.with_suffix(".tif"))
    finally:
        plt.close(figure)
    if export_ai:
        export_illustrator(stem.with_suffix(".svg"))
    legend = (
        "Supplementary figure. Longitudinal clinician-rated symptom items. "
        "a, MADRS items. b, YMRS items. Each color denotes one item, plotted "
        "in the original score units. Points indicate recorded assessments; "
        "lines connect successive available assessments and break at missing "
        "item values. Same-date assessments are retained separately. Dashed "
        "lines indicate DBS activation and the MADRS-defined sustained-response onset. "
        "Total scores are excluded. Total-score adjudications are not propagated "
        "to individual items."
    )
    (destination / "clinical_subscores_legend.txt").write_text(legend + "\n")
    metadata["figure"] = {
        "size_in": [7.09, 4.6],
        "tiff_dpi": 600,
        "item_colors": {
            s: dict(zip(metadata["items"][s], ITEM_COLORS, strict=False))
            for s in SCALES
        },
    }
    (destination / "figure_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(f"[supplement saved] {stem.with_suffix('.pdf')}")
    return metadata


if __name__ == "__main__":
    parser = argument_parser()
    parser.description = __doc__
    parser.add_argument(
        "--export-ai",
        action="store_true",
        help="Also export native editable-text AI using Illustrator.",
    )
    args = parser.parse_args()
    plot_subscores(
        args.config,
        workbook_path=args.workbook,
        from_cache=args.from_cache,
        export_ai=args.export_ai,
    )
