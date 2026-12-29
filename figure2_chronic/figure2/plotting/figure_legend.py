"""Build the data-aware manuscript legend saved with Figure 2."""

from __future__ import annotations

from typing import Any

from figure2.data_processing.associations.run_associations import CLINICAL_WINDOW

from .supplementary_table import two_significant


def _count_text(values: list[int]) -> str:
    return "[" + ", ".join(str(value) for value in values) + "]"


def _format_p_value(value: float) -> str:
    return two_significant(value)


def build_figure_legend(
    panel_a: dict[str, Any],
    panel_b: dict[str, Any],
    panel_e: dict[str, Any],
    panel_f: dict[str, Any],
) -> str:
    """Return a Nature-style legend with exact plotted sample sizes."""
    score_counts = {
        **panel_a["data"].groupby("target").size().astype(int).to_dict(),
        **panel_b["data"].groupby("target").size().astype(int).to_dict(),
    }
    histogram = panel_e["histogram_statistics"]
    if histogram.get("correction_method") != "none":
        raise ValueError("The main phase result must be standalone and unadjusted.")
    phase_p_label = "p"
    phase_p_value = float(histogram["p_value"])
    response_date = panel_e.get("response_start_date")
    response_description = (
        f"response period from {response_date} onward (inclusive)"
        if response_date
        else "designated response period"
    )
    statistics = panel_f["statistics"]
    features = panel_f["features"]
    phase_test_description = (
        "a two-sided calendar-block permutation of the mean difference "
    )
    permutation_description = (
        "Two-sided p values for correlations and the phase "
        f"comparison used {histogram.get('n_permutations', 10000):,} calendar-block "
        f"permutations ({histogram.get('block_days', 7)}-day blocks), preserving "
        "order and missingness within blocks and recomputing assessment windows. "
        "The final incomplete block remained fixed; intervening "
        "post-activation/pre-response days were excluded from the phase test. "
    )

    def heatmap_counts(target: str) -> list[int]:
        rows = statistics[
            statistics["target"].eq(target) & statistics["variable"].isin(features)
        ].set_index("variable")
        return [int(rows.loc[feature, "n_pairs"]) for feature in features]

    regression = statistics[
        statistics["target"].eq("MADRS") & statistics["variable"].eq("delta_r2")
    ]
    if len(regression) != 1:
        raise ValueError("Expected one MADRS-versus-delta-R2 result for the legend.")

    regression_n = int(regression.iloc[0]["n_pairs"])
    regression_row = regression.iloc[0]
    window_lo = int(regression_row.get("window_lo_days", CLINICAL_WINDOW[0]))
    window_hi = int(regression_row.get("window_hi_days", CLINICAL_WINDOW[1]))
    # Each scale has its own assessment dates and usable windows. Compactly
    # group equal count vectors, but never require scales to have equal counts.
    count_groups: dict[tuple[int, ...], list[str]] = {}
    for target in ("MADRS", "YMRS", "PHQ-8", "ASRM", "R²"):
        label = "ΔR²" if target == "R²" else target
        count_groups.setdefault(tuple(heatmap_counts(target)), []).append(label)

    sample_sizes = []
    for counts, labels in count_groups.items():
        label = (
            labels[0]
            if len(labels) == 1
            else ", ".join(labels[:-1]) + " and " + labels[-1]
        )
        sample_sizes.append(f"{_count_text(list(counts))} for {label}")
    sample_size_text = "; ".join(sample_sizes)
    end = panel_a.get("analysis_scope", {}).get("end_date")
    cutoff_description = (
        f"Observations were restricted through {end} (inclusive); "
        "unavailable periods are left blank. "
        if end
        else ""
    )

    def scope_count(scope):
        rows = statistics.loc[statistics.correction_scope.eq(scope)]
        counts = rows.correction_n_tests.dropna().unique()
        if len(counts) != 1:
            raise ValueError(f"Legend needs one finalized correction size for {scope}.")
        return int(counts[0])

    correction_description = (
        "Within each hemisphere, symptom–ΔR² associations were "
        "FDR-adjusted together using Benjamini–Hochberg for "
        f"MADRS, YMRS, PHQ-8 and ASRM ({scope_count('symptom_neural')} tests). "
        "The pre/post comparison was a separate hypothesis with an unadjusted "
        "p value in each hemisphere. Wearable p values were FDR-adjusted separately "
        f"across {scope_count('wearable_clinical')} wearable–clinical tests, "
        f"{scope_count('wearable_self_report')} wearable–self-report tests, and "
        f"{scope_count('exploratory_wearable_neural')} wearable–neural "
        "tests within each hemisphere. Shared wearable–symptom tests were "
        "counted once. "
        "Stars denote FDR-adjusted p values for correlations and "
        "unadjusted p values for the standalone phase test "
    )

    title = (
        "Figure 2 | Longitudinal chronic neural and behavioral markers reflect "
        "clinical depression severity. "
        if panel_e["hemisphere"] == "right"
        else "Supplementary Figure 2 | Longitudinal clinical, behavioral and "
        "left-hemisphere neural dynamics. "
    )
    return (
        f"{title}{cutoff_description}"
        "a, Clinician-rated MADRS and YMRS scores "
        "aligned to surgery and DBS activation (n = "
        f"{score_counts['MADRS']} MADRS and {score_counts['YMRS']} YMRS). "
        "b, Self-reported PHQ-8 and ASRM scores on the same timeline (n = "
        f"{score_counts['PHQ-8']} PHQ-8 and {score_counts['ASRM']} ASRM). Points "
        "denote assessments and lines connect observations. c,d, Local-time "
        f"Oura metabolic equivalents (METs) and {panel_e['hemisphere']}-hemisphere "
        "9-Hz LFP power (within-day z score), respectively; white denotes "
        "unavailable data. e, Daily change in held-out AR(1) neural "
        "predictability (ΔR²) "
        "relative to the pre-DBS mean. Yellow, pre-DBS; gray, post-activation "
        "before sustained response (excluded from the phase comparison); blue, "
        "sustained response; black line, 14-day rolling mean. Marginal "
        f"histograms compare pre-DBS (n = {histogram['pre_n']} days) and the "
        f"{response_description} (n = {histogram['response_n']} days) using "
        f"{phase_test_description}"
        f"({phase_p_label} = {_format_p_value(phase_p_value)}; n.s., p ≥ 0.05). "
        "Response onset is the first of two consecutive MADRS assessments with "
        "≥50% reduction from the presurgical baseline. "
        "f, Left, MADRS "
        f"versus mean ΔR² in non-overlapping [{window_lo}, {window_hi})-day "
        "pre-assessment "
        f"windows (n = {regression_n} assessments); line is a least-squares "
        "visual guide and ρ is Spearman rank correlation. Right, Spearman "
        "correlations of clinician-rated scores, self-reports and same-day ΔR² "
        "with Oura features. MADRS and YMRS use the same pre-assessment windows; "
        "PHQ-8 and ASRM use the preceding seven calendar days, excluding the "
        "assessment day. Horizontal lines separate clinician-rated, "
        "self-report and neural targets. For columns [efficiency, duration, "
        "sedentary time, steps, amplitude (RA), stability (IS), variability (IV)], n = "
        f"{sample_size_text}. Amplitude, relative amplitude (RA); "
        "stability, interdaily stability (IS); variability, intradaily "
        f"variability (IV). {permutation_description}{correction_description}"
        "(*p < 0.05, **p < 0.01, ***p < 0.001). "
        "Correlation p values are FDR-adjusted; standalone phase p values "
        "are unadjusted."
    )
