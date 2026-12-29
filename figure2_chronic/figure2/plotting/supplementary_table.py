"""Generate supplementary CSV tables and their caption."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from figure2.data_processing.associations.run_associations import (
    ASSOCIATION_DIRECTORY,
    BLOCK_MEAN_TEST,
    BLOCK_SPEARMAN_TEST,
    CLINICAL_WINDOW,
    POLICY_ID,
    SCORE_TARGETS,
    SELF_REPORT_WINDOW,
    WEARABLE_SYMPTOM_SCOPES,
    _validate_bilateral,
)
from figure2.data_processing.common import (
    clinical_response,
    load_config,
    validate_analysis_scope,
)

LABELS = {
    "sleep_efficiency": "Sleep efficiency",
    "sleep_total_sleep_duration": "Sleep duration",
    "sleep_awake_time": "Awake time during sleep",
    "sleep_light_sleep_duration": "Light-sleep duration",
    "sleep_deep_sleep_duration": "Deep-sleep duration",
    "sleep_latency": "Sleep latency",
    "sleep_rem_sleep_duration": "REM-sleep duration",
    "daily_activity_sedentary_time": "Sedentary time",
    "daily_activity_steps": "Steps",
    "daily_activity_average_met_minutes": "Mean activity METs",
    "daily_activity_high_activity_met_minutes": "High-intensity activity MET-min",
    "daily_activity_low_activity_met_minutes": "Low-intensity activity MET-min",
    "daily_activity_medium_activity_met_minutes": "Moderate-intensity activity MET-min",
    "daily_activity_resting_time": "Resting time",
    "daily_activity_sedentary_met_minutes": "Sedentary MET-min",
    "circadian_RA": "Relative amplitude (RA)",
    "circadian_IS": "Interdaily stability (IS)",
    "circadian_IV": "Intradaily variability (IV)",
    "daily_spo2_spo2_percentage_average": "Mean oxygen saturation (SpO₂)",
    "sleep_average_breath": "Sleep respiratory rate",
    "sleep_average_heart_rate": "Sleep heart rate",
    "sleep_average_hrv": "Sleep heart-rate variability",
    "delta_r2": "Mean daily ΔR²",
}
SUPPLEMENTARY_TABLE_NUMBER = 3

SECTION = {
    **dict.fromkeys(WEARABLE_SYMPTOM_SCOPES, "A"),
    "exploratory_wearable_neural": "B",
    "symptom_neural": "C",
}


def build_tables(statistics: pd.DataFrame, manifest: pd.DataFrame):
    """Deduplicate genuinely shared tests, retaining every tested association."""
    _validate_bilateral(statistics)
    if not statistics.correction_status.eq("complete").all():
        raise ValueError("Supplementary tables require finalized corrections.")
    if set(statistics.block_days) != {7}:
        raise ValueError("Export only the main seven-day block results.")
    features = manifest.sort_values("feature_order").set_index("variable")
    tested = set(statistics.loc[statistics.target.eq("R²"), "variable"])
    if set(features.index) != tested:
        raise ValueError(
            "Feature manifest does not match the tested wearable measures."
        )
    expected_counts = {
        **dict.fromkeys(WEARABLE_SYMPTOM_SCOPES, len(features) * 2),
        "exploratory_wearable_neural": len(features),
        "symptom_neural": len(SCORE_TARGETS),
        "phase_comparison": 1,
    }
    for scope, rows in statistics.groupby("correction_scope"):
        method = "none" if scope == "phase_comparison" else "fdr_bh"
        if (
            not rows.correction_n_tests.eq(expected_counts[scope]).all()
            or not rows.correction_method.eq(method).all()
        ):
            raise ValueError(f"Saved correction definition is inconsistent: {scope}")
    shared = statistics.loc[statistics.correction_scope.isin(WEARABLE_SYMPTOM_SCOPES)]
    sides = {
        side: shared.loc[shared.hemisphere.eq(side)]
        .set_index(["target", "variable"])
        .sort_index()
        for side in ("right", "left")
    }
    for column in (
        "spearman_rho",
        "n_pairs",
        "p_value",
        "adjusted_p_value",
        "n_permutations",
        "n_valid_permutations",
        "n_extreme_permutations",
        "correction_n_tests",
        "window_lo_days",
        "window_hi_days",
    ):
        if not np.allclose(
            sides["right"][column],
            sides["left"][column],
            rtol=0,
            atol=1e-12,
            equal_nan=True,
        ):
            raise ValueError(f"Shared wearable–symptom results disagree: {column}")
    selected = statistics.loc[
        ~statistics.target.eq("Pre-DBS vs response")
        & ~(
            statistics.correction_scope.isin(WEARABLE_SYMPTOM_SCOPES)
            & statistics.hemisphere.eq("left")
        )
    ].copy()
    if not selected.test.eq(BLOCK_SPEARMAN_TEST).all():
        raise ValueError("Expected finalized block-permutation Spearman results.")
    records = []
    for row in selected.itertuples():
        section = SECTION[row.correction_scope]
        window = (
            "Same day"
            if row.target == "R²"
            else (
                "[-16, -2) days" if row.target in {"MADRS", "YMRS"} else "[-7, 0) days"
            )
        )
        records.append(
            {
                "section": section,
                "hemisphere": "Not applicable"
                if section == "A"
                else row.hemisphere.title(),
                "outcome": "Daily ΔR²" if row.target == "R²" else row.target,
                "measure": LABELS.get(
                    row.variable,
                    features.loc[row.variable, "display_label"]
                    if row.variable != "delta_r2"
                    else "Mean daily ΔR²",
                ),
                "category": features.loc[row.variable, "category"]
                if row.variable != "delta_r2"
                else "Neural",
                "n_pairs": int(row.n_pairs),
                "spearman_rho": row.spearman_rho,
                "p_value": row.p_value,
                "fdr_adjusted_p_value": row.adjusted_p_value,
                "significant_fdr_0_05": bool(
                    np.isfinite(row.adjusted_p_value) and row.adjusted_p_value < 0.05
                ),
                "correction_group": row.correction_scope,
                "n_tests_in_correction": int(row.correction_n_tests),
                "window": window,
                "block_days": int(row.block_days),
                "permutation_status": row.permutation_status,
                "test": row.test,
                "variable": row.variable,
                "_feature_order": features.loc[row.variable, "feature_order"]
                if row.variable != "delta_r2"
                else -1,
                "_outcome_order": SCORE_TARGETS.index(row.target)
                if row.target in SCORE_TARGETS
                else 0,
            }
        )
    associations = (
        pd.DataFrame(records)
        .sort_values(
            ["section", "hemisphere", "_outcome_order", "_feature_order"],
            key=lambda x: (
                x.map({"Not applicable": 0, "Right": 1, "Left": 2})
                if x.name == "hemisphere"
                else x
            ),
        )
        .drop(columns=["_feature_order", "_outcome_order"])
        .reset_index(drop=True)
    )
    phase = statistics.loc[statistics.target.eq("Pre-DBS vs response")]
    if (
        len(phase) != 2
        or not phase.test.eq(BLOCK_MEAN_TEST).all()
        or not phase.correction_method.eq("none").all()
    ):
        raise ValueError(
            "Expected one standalone, unadjusted phase test per hemisphere."
        )
    phase = phase[
        [
            "hemisphere",
            "pre_n",
            "response_n",
            "pre_mean_observed",
            "pre_sd_observed",
            "response_mean_observed",
            "response_sd_observed",
            "mean_difference_observed",
            "p_value",
            "block_days",
            "permutation_status",
            "test",
        ]
    ].copy()
    phase["hemisphere"] = phase.hemisphere.str.title()
    for column in (
        "pre_n",
        "response_n",
        "block_days",
    ):
        phase[column] = phase[column].astype(int)
    return associations, phase.reset_index(drop=True)


def table_caption(
    associations: pd.DataFrame, number: int = SUPPLEMENTARY_TABLE_NUMBER
) -> str:
    counts = associations.groupby("correction_group").n_tests_in_correction.first()
    return (
        f"Supplementary Table {number}. Longitudinal multimodal associations.\n\n"
        "Within-participant analyses of one individual with bipolar disorder. "
        "n denotes complete pairs of assessments (A and C) or days (B), "
        "not participants. "
        "ρ denotes Spearman rank correlation. Two-sided permutation p values used "
        "shuffles of seven-calendar-day blocks, recalculating assessment "
        "means and coverage after each shuffle. "
        "MADRS/YMRS used [-16, -2)-day pre-assessment windows; PHQ-8/ASRM used "
        "[-7, 0)-day windows; brackets include the first boundary and exclude "
        "the second. "
        "Wearable–neural associations used same-day pairs. "
        "Benjamini–Hochberg FDR adjustment included "
        f"{counts['wearable_clinical']} wearable–clinical tests and "
        f"{counts['wearable_self_report']} wearable–self-report tests "
        "in separate groups (A), "
        f"{counts['exploratory_wearable_neural']} wearable–neural tests within "
        "each hemisphere (B), and "
        f"{counts['symptom_neural']} symptom–neural tests within each hemisphere (C). "
        "Identical wearable–symptom tests are reported once. Bold adjusted p values "
        "indicate unrounded FDR-adjusted p < 0.05. The Word table displays two "
        "significant figures; CSV exports retain full numerical precision. "
        "NA denotes an unavailable test.\n\n"
        "D reports the separate pre-DBS versus sustained-response phase comparisons. "
        "Values are mean ± sample SD; n counts days. Mean differences are "
        "response minus pre-DBS. "
        "Response onset is the first of two consecutive MADRS assessments "
        "showing ≥50% "
        "reduction from the presurgical baseline. Phase p values are two-sided "
        "seven-day "
        "block-permutation estimates and are unadjusted, as separate hypotheses. "
        "Pre-DBS mean ΔR² is zero by construction.\n\n"
        "Abbreviations: MADRS, Montgomery–Åsberg Depression Rating Scale; "
        "YMRS, Young Mania Rating Scale; PHQ-8, Patient Health Questionnaire-8; "
        "ASRM, Altman Self-Rating Mania Scale; ΔR², held-out daily AR(1) R² "
        "minus the hemisphere-specific pre-DBS mean; "
        "RA, relative amplitude; IS, interdaily stability; IV, intradaily variability; "
        "REM, rapid eye movement; MET, metabolic equivalent; "
        "SpO₂, peripheral oxygen saturation."
    )


def export_supplementary(
    config_path="config.yaml", *, number=SUPPLEMENTARY_TABLE_NUMBER
) -> Path:
    """Validate saved analyses and export complete main-results CSVs and caption."""
    if number < 1:
        raise ValueError("Supplementary table number must be positive.")
    config = load_config(config_path)
    base = Path(config.get("paths", {}).get("results_dir", "results")).expanduser()
    frames, manifests, displayed_manifests, provenance = [], [], [], {}
    for hemisphere in ("right", "left"):
        directory = base / hemisphere / "misc/associations" / ASSOCIATION_DIRECTORY
        metadata = json.loads((directory / "analysis_metadata.json").read_text())
        validate_analysis_scope(metadata, config)
        expected_response = clinical_response(
            config, pd.read_csv(base / hemisphere / "misc/clinical/clinical_scores.csv")
        )
        if (
            metadata.get("correction_status") != "complete"
            or metadata.get("correction_policy", {}).get("id") != POLICY_ID
            or metadata.get("pre_post_comparison", {}).get("response_definition")
            != expected_response
        ):
            raise ValueError(
                "Finalize current bilateral associations before exporting."
            )
        for target, window in [
            ("MADRS", CLINICAL_WINDOW),
            ("YMRS", CLINICAL_WINDOW),
            ("PHQ-8", SELF_REPORT_WINDOW),
            ("ASRM", SELF_REPORT_WINDOW),
        ]:
            if metadata["assessment_windows"].get(target) != list(window):
                raise ValueError("Saved assessment windows are outdated.")
        for name in ("associations_full.csv", "pre_post_statistics.csv"):
            path = directory / name
            frame = pd.read_csv(path)
            if not frame.hemisphere.eq(hemisphere).all():
                raise ValueError("Saved hemisphere labels do not match their source.")
            frames.append(frame)
            provenance[f"{hemisphere}/{name}"] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        manifests.append(pd.read_csv(directory / "features_full.csv"))
        displayed_path = directory / "features_primary.csv"
        displayed_manifests.append(pd.read_csv(displayed_path))
        provenance[f"{hemisphere}/features_primary.csv"] = hashlib.sha256(
            displayed_path.read_bytes()
        ).hexdigest()
    pd.testing.assert_frame_equal(manifests[0], manifests[1], check_exact=True)
    pd.testing.assert_frame_equal(
        displayed_manifests[0], displayed_manifests[1], check_exact=True
    )
    all_statistics = pd.concat(frames, ignore_index=True)
    tables, phase = build_tables(all_statistics, manifests[0])
    displayed_variables = displayed_manifests[0].variable.tolist()
    if not set(displayed_variables).issubset(manifests[0].variable):
        raise ValueError("Displayed measures must belong to the complete results.")
    # Summarize plotted wearable measures and all four symptom–neural tests.
    # Retain the original corrections when selecting the smaller summary.
    displayed = tables.loc[
        (tables.section.isin(["A", "B"]) & tables.variable.isin(displayed_variables))
        | tables.section.eq("C")
    ]
    output = base / "supplementary" / f"table_{number}"
    output.mkdir(parents=True, exist_ok=True)
    tables.to_csv(
        output / f"supplementary_table_{number}_associations.csv", index=False
    )
    phase.to_csv(
        output / f"supplementary_table_{number}_phase_comparisons.csv", index=False
    )
    manuscript = base / "manuscript"
    manuscript.mkdir(parents=True, exist_ok=True)
    displayed.to_csv(manuscript / "figure_associations.csv", index=False)
    (output / f"supplementary_table_{number}_caption.txt").write_text(
        table_caption(tables, number) + "\n"
    )
    (output / "provenance.json").write_text(
        json.dumps(
            {
                "source_sha256": provenance,
                "association_rows": len(tables),
                "phase_rows": len(phase),
                "main_block_days": 7,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"[supplementary table] {len(tables)} associations, "
        f"{len(phase)} phase comparisons: {output}"
    )
    return output


def export_panel_f_tables(config_path: str | Path = "config.yaml") -> Path:
    """Read finalized statistics only; never recalculate correlations or p values."""
    from .panelE import _load_inputs, panel_f_correlations

    config = load_config(config_path)
    base = Path(config.get("paths", {}).get("results_dir", "results")).expanduser()
    tables = {}
    for hemisphere in ("right", "left"):
        directory = base / hemisphere / "misc/associations" / ASSOCIATION_DIRECTORY
        metadata = json.loads((directory / "analysis_metadata.json").read_text())
        validate_analysis_scope(metadata, config)
        if (
            metadata.get("correction_status") != "complete"
            or metadata.get("correction_policy", {}).get("id") != POLICY_ID
        ):
            raise ValueError("Finalize bilateral corrections before exporting Panel F.")
        statistics, manifest, _ = _load_inputs(
            directory, "primary", str(config["patient_id"]), hemisphere
        )
        tables[hemisphere] = panel_f_correlations(
            {
                "statistics": statistics,
                "manifest": manifest,
                "features": manifest.variable.tolist(),
                "hemisphere": hemisphere,
            }
        )

    # Validate both inputs before writing any output; never combine stale CSVs.
    for hemisphere, table in tables.items():
        destination = base / hemisphere / "full_figure"
        destination.mkdir(parents=True, exist_ok=True)
        table.to_csv(destination / "panel_f_correlations.csv", index=False)
    combined = base / "manuscript/panel_f_correlations.csv"
    combined.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables.values(), ignore_index=True).to_csv(combined, index=False)
    print(f"[saved] {combined}")
    return combined


def two_significant(value) -> str:
    """Readable numeric estimates, without thresholding small p values to zero."""
    number = float(value)
    if not math.isfinite(number):
        return "NA"
    if number == 0:
        return "0.00"
    rounded = float(f"{number:.2g}")
    places = max(0, 1 - math.floor(math.log10(abs(rounded))))
    return f"{rounded:.{places}f}" if places <= 6 else f"{rounded:.1e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml", type=Path)
    parser.add_argument("--number", default=SUPPLEMENTARY_TABLE_NUMBER, type=int)
    parser.add_argument(
        "--panel-f-only",
        action="store_true",
        help="Export only the displayed Panel F correlations from finalized results.",
    )
    args = parser.parse_args()
    if args.panel_f_only:
        export_panel_f_tables(args.config)
        return
    export_supplementary(args.config, number=args.number)


if __name__ == "__main__":
    main()
