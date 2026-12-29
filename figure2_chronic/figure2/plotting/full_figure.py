"""Assemble the Nature half-page Figure 2 from modular Panels A-F."""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image

from figure2.data_processing.associations.run_associations import (
    BLOCK_MEAN_TEST,
    BLOCK_SPEARMAN_TEST,
    CLINICAL_WINDOW,
    POLICY_ID,
)
from figure2.data_processing.common import (
    analysis_end_date,
    selected_hemisphere,
    validate_analysis_scope,
    validate_response_definition,
)

from .common import FONT, PANEL_FONT, SMALL_FONT, load_config, results_dir
from .figure_legend import build_figure_legend
from .illustrator import export_illustrator
from .panelA import draw_panel_a, draw_self_report_panel
from .panelB import draw_panel_b
from .panelC import draw_panel_c
from .panelD import draw_panel_d
from .panelE import draw_panel_e, panel_f_correlations
from .supplementary_table import export_panel_f_tables

PanelEMode = Literal["primary", "full"]


@dataclass(frozen=True)
class Style:
    """Fixed geometry for the 88.9 × 169.9 mm Nature figure."""

    width_in: float = 3.50
    height_in: float = 6.69
    left: float = 0.185
    right: float = 0.965
    top: float = 0.96
    bottom: float = 0.03
    height_ratios: tuple[float, ...] = (0.62, 0.62, 0.96, 0.96, 0.88, 1.52)
    hspace: float = 0.16
    panel_letter_x: float = 0.008
    panel_letter_y: float = -0.015
    panel_f_letter_offset: float = 0.025
    right_gap: float = 0.008
    right_slot_width: float = 0.075
    colorbar_width: float = 0.012
    f_regression_fraction: float = 0.75
    f_gap: float = 0.105
    f_vertical_shift: float = 0.025
    f_heatmap_height_fraction: float = 0.65


def _add_panel_letter(
    fig: plt.Figure,
    axis: plt.Axes,
    letter: str,
    style: Style,
) -> None:
    y_offset = style.panel_letter_y + (
        style.panel_f_letter_offset if letter == "F" else 0
    )
    fig.text(
        style.panel_letter_x,
        axis.get_position().y1 + y_offset,
        letter.lower(),
        fontsize=PANEL_FONT,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def _add_event_lines(
    fig: plt.Figure,
    axes: list[plt.Axes],
    reference: plt.Axes,
    events: list[tuple[float, str]],
) -> None:
    bottom = min(axis.get_position().y0 for axis in axes)
    top = max(axis.get_position().y1 for axis in axes)

    for x_value, label in events:
        display_x = reference.transData.transform((x_value, 0))[0]
        figure_x = fig.transFigure.inverted().transform((display_x, 0))[0]
        fig.add_artist(
            mpl.lines.Line2D(
                [figure_x, figure_x],
                [bottom, top],
                transform=fig.transFigure,
                color="#ff1493",
                linestyle="--",
                lw=0.7,
                alpha=0.9,
                zorder=50,
            )
        )
        reference.text(
            x_value,
            1.035,
            label,
            transform=reference.get_xaxis_transform(),
            ha="left" if label == "DBS on" else "right",
            va="bottom",
            fontsize=SMALL_FONT,
            color="#ff1493",
        )


def _place_colorbar(
    plot_axis: plt.Axes,
    colorbar_axis: plt.Axes,
    plot_right: float,
    style: Style,
) -> None:
    position = plot_axis.get_position()
    colorbar_axis.set_position(
        [
            plot_right + style.right_gap,
            position.y0,
            style.colorbar_width,
            position.height,
        ]
    )


def _place_histogram(
    plot_axis: plt.Axes,
    histogram_axis: plt.Axes,
    plot_right: float,
    style: Style,
) -> None:
    position = plot_axis.get_position()
    histogram_axis.set_position(
        [
            plot_right + style.right_gap,
            position.y0,
            style.right_slot_width,
            position.height,
        ]
    )


def _place_panel_f(
    regression_axis: plt.Axes,
    heatmap_axis: plt.Axes,
    colorbar_axis: plt.Axes,
    *,
    plot_left: float,
    plot_right: float,
    style: Style,
) -> None:
    row = heatmap_axis.get_position()
    side = row.height * style.f_regression_fraction
    y = row.y0 + 0.5 * (row.height - side) + style.f_vertical_shift

    regression_axis.set_position([plot_left, y, side, side])
    heatmap_left = plot_left + side + style.f_gap
    heatmap_height = side * style.f_heatmap_height_fraction
    heatmap_y = y + 0.5 * (side - heatmap_height)
    heatmap_axis.set_position(
        [
            heatmap_left,
            heatmap_y,
            plot_right - heatmap_left,
            heatmap_height,
        ]
    )

    heatmap_position = heatmap_axis.get_position()
    colorbar_axis.set_position(
        [
            plot_right + style.right_gap,
            heatmap_position.y0,
            style.colorbar_width,
            heatmap_position.height,
        ]
    )


def _save_rgb_tiff(
    figure: plt.Figure,
    path: Path,
    *,
    dpi: int = 600,
) -> None:
    """Save a flattened RGB TIFF with lossless LZW compression."""
    buffer = io.BytesIO()
    figure.savefig(
        buffer,
        format="png",
        dpi=dpi,
        facecolor="white",
    )
    buffer.seek(0)
    with Image.open(buffer) as rendered:
        rendered.convert("RGB").save(
            path,
            format="TIFF",
            compression="tiff_lzw",
            dpi=(dpi, dpi),
        )


def plot_full_figure(
    config_path: str | Path = "config.yaml",
    *,
    panel_e_mode: PanelEMode = "primary",
    export_ai: bool = False,
) -> dict[str, Any]:
    """Render and save the complete Figure 2 without recomputing panel data."""
    config_path = Path(config_path)
    config = load_config(config_path)
    hemisphere = selected_hemisphere(config)
    style = Style()
    patient_id = str(config["patient_id"])
    results = results_dir(config)
    metadata_path = results / "misc/associations/score_windows/analysis_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            "Run associations and bilateral corrections before plotting."
        )
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("correction_status") != "complete":
        raise ValueError(
            "Bilateral correction is pending. Run python run.py corrections "
            "before exporting the main figure."
        )
    if metadata.get("correction_policy", {}).get("id") != POLICY_ID:
        raise ValueError(
            "Saved correction policy is outdated. Run python run.py corrections "
            "before exporting the main figure."
        )
    if metadata.get("pre_post_comparison", {}).get("test") != BLOCK_MEAN_TEST:
        raise ValueError(
            "Saved phase method is outdated. Run python run.py "
            "associations --hemisphere both before exporting the main figure."
        )
    windows = metadata.get("assessment_windows", {})
    if any(
        windows.get(target) != list(CLINICAL_WINDOW) for target in ("MADRS", "YMRS")
    ):
        raise ValueError(
            "Saved clinical window is outdated. Run python run.py "
            "associations --hemisphere both before exporting the main figure."
        )

    validate_analysis_scope(metadata, config)
    validate_response_definition(metadata, config)

    figure = plt.figure(figsize=(style.width_in, style.height_in))
    grid = figure.add_gridspec(
        6,
        1,
        left=style.left,
        right=style.right - style.right_gap - style.right_slot_width,
        top=style.top,
        bottom=style.bottom,
        height_ratios=style.height_ratios,
        hspace=style.hspace,
    )

    ax_a = figure.add_subplot(grid[0, 0])
    ax_b = figure.add_subplot(grid[1, 0], sharex=ax_a)
    ax_c = figure.add_subplot(grid[2, 0], sharex=ax_a)
    ax_d = figure.add_subplot(grid[3, 0], sharex=ax_a)
    ax_e = figure.add_subplot(grid[4, 0], sharex=ax_a)
    ax_f_row = figure.add_subplot(grid[5, 0])
    ax_f_row.axis("off")

    cax_c = figure.add_axes([0, 0, 0.01, 0.1])
    cax_d = figure.add_axes([0, 0, 0.01, 0.1])
    ax_e_hist = figure.add_axes([0, 0, 0.01, 0.1])
    ax_f_reg = figure.add_axes([0, 0, 0.1, 0.1])
    ax_f_heat = figure.add_axes([0, 0, 0.1, 0.1])
    cax_f = figure.add_axes([0, 0, 0.01, 0.1])

    payload_a = draw_panel_a(
        ax=ax_a,
        config_path=config_path,
        patient_id=patient_id,
        show_y_labels=True,
        font_size=FONT,
    )
    payload_b = draw_self_report_panel(
        ax=ax_b,
        config_path=config_path,
        patient_id=patient_id,
        show_y_labels=True,
        font_size=FONT,
    )
    payload_c = draw_panel_b(
        ax=ax_c,
        cax=cax_c,
        config_path=config_path,
        patient_id=patient_id,
        show_y_labels=True,
        font_size=FONT,
        small_font_size=SMALL_FONT,
    )
    payload_d = draw_panel_c(
        ax=ax_d,
        cax=cax_d,
        config_path=config_path,
        patient_id=patient_id,
        show_y_labels=True,
        font_size=FONT,
        small_font_size=SMALL_FONT,
    )
    payload_e = draw_panel_d(
        ax=ax_e,
        histogram_ax=ax_e_hist,
        config_path=config_path,
        patient_id=patient_id,
        show_y_labels=True,
        font_size=FONT,
        small_font_size=SMALL_FONT,
    )
    payload_f = draw_panel_e(
        regression_ax=ax_f_reg,
        heatmap_ax=ax_f_heat,
        colorbar_ax=cax_f,
        config_path=config_path,
        patient_id=patient_id,
        mode=panel_e_mode,
        font_size=FONT,
        small_font_size=SMALL_FONT,
        tiny_font_size=SMALL_FONT,
    )
    if not payload_f["statistics"]["test"].eq(BLOCK_SPEARMAN_TEST).all():
        plt.close(figure)
        raise ValueError(
            "Unsupported phase/correlation method combination; rerun associations."
        )

    shared_xlim = (
        min(payload_a["xlim"][0], payload_b["xlim"][0]),
        max(payload_a["xlim"][1], payload_b["xlim"][1]),
    )
    end = analysis_end_date(config)
    if end is not None:
        # Show the specified endpoint, leaving unavailable modalities blank;
        # never extend symptom curves or manufacture neural observations.
        shared_xlim = (shared_xlim[0], (end - payload_a["dbs_on"]).days + 0.5)
    for axis in (ax_a, ax_b, ax_c, ax_d, ax_e):
        axis.set_xlim(*shared_xlim)
    for axis in (ax_a, ax_b, ax_c, ax_d):
        axis.tick_params(axis="x", labelbottom=False)

    plot_left, plot_right = ax_a.get_position().x0, ax_a.get_position().x1
    _place_colorbar(ax_c, cax_c, plot_right, style)
    _place_colorbar(ax_d, cax_d, plot_right, style)
    _place_histogram(ax_e, ax_e_hist, plot_right, style)

    ax_f_heat.set_position(ax_f_row.get_position())
    _place_panel_f(
        ax_f_reg,
        ax_f_heat,
        cax_f,
        plot_left=plot_left,
        plot_right=plot_right,
        style=style,
    )

    _add_event_lines(
        figure,
        [ax_a, ax_b, ax_c, ax_d, ax_e],
        ax_a,
        payload_a["events"],
    )
    # Keep the in-plot key above the figure-spanning event lines.
    phase_legend = ax_e.get_legend()
    phase_legend.remove()
    figure.add_artist(phase_legend)
    phase_legend.set_zorder(60)
    for letter, axis in zip(
        "ABCDEF",
        (ax_a, ax_b, ax_c, ax_d, ax_e, ax_f_reg),
    ):
        _add_panel_letter(figure, axis, letter, style)

    output_dir = results / "full_figure"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "figure2"
    svg_path = output_dir / f"{stem}.svg"
    pdf_path = output_dir / f"{stem}.pdf"
    tiff_path = output_dir / f"{stem}.tif"
    legend_path = output_dir / f"{stem}_legend.txt"

    figure_name = "Figure 2" if hemisphere == "right" else "Supplementary Figure 2"
    export_metadata = {"Title": f"{figure_name}: {hemisphere}-hemisphere neural data"}
    with mpl.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        figure.savefig(svg_path, format="svg", metadata=export_metadata)
        figure.savefig(pdf_path, format="pdf", metadata=export_metadata)
    _save_rgb_tiff(figure, tiff_path)
    # Keep the hemisphere-labelled PDF synchronized with the canonical export.
    (output_dir / f"{stem}_{hemisphere}.pdf").write_bytes(pdf_path.read_bytes())
    legend = build_figure_legend(
        payload_a,
        payload_b,
        payload_e,
        payload_f,
    )
    legend_path.write_text(legend + "\n", encoding="utf-8")
    panel_e_legend = (
        "Panel e. Yellow: pre-DBS. Gray: after DBS activation but before the "
        "MADRS-defined sustained-response period (excluded from the phase "
        "comparison). Blue: sustained response (≥50% MADRS reduction from the "
        "presurgical baseline at two consecutive assessments, dated to the first). "
        "Black line: trailing "
        "14-day mean ΔR². The histogram compares yellow and blue days only. "
        "Two-sided 7-day block permutation test, 10,000 draws; unadjusted p. "
        "n.s., p ≥ 0.05; *, p < 0.05; **, p < 0.01; ***, p < 0.001."
    )
    (output_dir / "panel_e_legend.txt").write_text(
        panel_e_legend + "\n", encoding="utf-8"
    )
    table_path = output_dir / "panel_f_correlations.csv"
    panel_f_correlations(payload_f).to_csv(table_path, index=False)
    (output_dir / f"{stem}_metadata.json").write_text(
        json.dumps(
            {
                "hemisphere": hemisphere,
                "analysis_scope": payload_a["analysis_scope"],
                "response_period": metadata.get("pre_post_comparison", {}),
                "observed_data_end_dates": metadata.get("observed_data_end_dates", {}),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    plt.close(figure)

    print(f"[saved] {svg_path}")
    print(f"[saved] {pdf_path}")
    print(f"[saved] {tiff_path}")
    print(f"[saved] {legend_path}")
    ai_path = export_illustrator(svg_path) if export_ai else None
    return {
        "A": payload_a,
        "B": payload_b,
        "C": payload_c,
        "D": payload_d,
        "E": payload_e,
        "F": payload_f,
        "svg": svg_path,
        "pdf": pdf_path,
        "tiff": tiff_path,
        "legend": legend_path,
        "panel_f_table": table_path,
        "ai": ai_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export-ai", action="store_true", help="Export native AI using Illustrator."
    )
    args = parser.parse_args()
    plot_full_figure(panel_e_mode="primary", export_ai=args.export_ai)
    export_panel_f_tables()


if __name__ == "__main__":
    main()
