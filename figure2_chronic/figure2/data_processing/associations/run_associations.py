"""Association analyses: windows, Spearman tests, block permutations and FDR.

Wearable-neural comparisons use same-day observations. Clinical and self-report
associations use their specified pre-assessment windows. Seven-day calendar
blocks preserve order within blocks; missingness moves with the shuffled data.
Finalize the correction groups across both processed hemispheres before plotting.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from math import factorial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from figure2.data_processing.associations.build_behavior_df import CircadianConfig
from figure2.data_processing.clinical.corrections import apply_clinical_score_overrides
from figure2.data_processing.common import (
    analysis_scope_metadata,
    clinical_response,
    load_config,
    load_study_dates,
    misc_dir,
    restrict_analysis_dates,
    selected_hemisphere,
    validate_analysis_scope,
)

# Settings and assessment windows

ASSOCIATION_DIRECTORY = "score_windows"
CLINICAL_WINDOW = (-16, -2)
SELF_REPORT_WINDOW = (-7, 0)
MIN_PAIRS = 4
MIN_WINDOW_DAYS = 3
MIN_WINDOW_COVERAGE = 0.50


def score_window(target: str) -> tuple[int, int]:
    """Return half-open calendar-day offsets relative to an assessment."""
    if target in {"Clinical", "MADRS", "YMRS"}:
        return CLINICAL_WINDOW
    if target in {"PHQ-8", "ASRM"}:
        return SELF_REPORT_WINDOW
    if target == "R²":
        return (0, 1)
    raise ValueError(f"No assessment window defined for {target}.")


def score_window_description(target: str) -> str:
    """Describe the window without hiding the instrument-specific choice."""
    if target in {"MADRS", "YMRS"}:
        lo, hi = CLINICAL_WINDOW
        return f"non-overlapping [{lo}, {hi})-day pre-assessment window"
    if target in {"PHQ-8", "ASRM"}:
        return "preceding seven calendar days, excluding assessment day"
    raise ValueError(f"No assessment window defined for {target}.")


# Calendar-block permutation tests

BLOCK_METHOD = "calendar_block_shuffle"
BLOCK_SPEARMAN_TEST = "Two-sided calendar-block permutation of Spearman rho"
BLOCK_MEAN_TEST = "Two-sided calendar-block permutation of mean difference"


@dataclass(frozen=True)
class PermutationConfig:
    block_days: int = 7
    n_permutations: int = 10000
    seed: int = 53761
    sensitivity_block_days: tuple[int, ...] = (14, 28)

    def __post_init__(self) -> None:
        for name in ("block_days", "n_permutations", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer.")
        if self.block_days < 2 or self.n_permutations < 99 or self.seed < 0:
            raise ValueError("Use blocks >=2 days, >=99 permutations, and seed >=0.")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 2
            for value in self.sensitivity_block_days
        ):
            raise ValueError("Sensitivity block lengths must be integers >=2.")

    @classmethod
    def from_config(cls, config: dict) -> PermutationConfig:
        settings = config.get("statistics", {})
        unknown = set(settings) - {
            "block_days",
            "n_permutations",
            "seed",
            "sensitivity_block_days",
        }
        if unknown:
            raise ValueError(f"Unknown statistics settings: {sorted(unknown)}")
        return cls(
            **{
                **settings,
                "sensitivity_block_days": tuple(
                    settings.get("sensitivity_block_days", (14, 28))
                ),
            }
        )

    @property
    def block_lengths(self) -> tuple[int, ...]:
        return tuple(dict.fromkeys((self.block_days, *self.sensitivity_block_days)))


class CalendarBlocks:
    """Uniform permutations of complete, non-overlapping calendar blocks.

    The final incomplete block stays fixed. Values and missingness move
    together; days inside blocks are never shuffled or compressed. Each RNG
    draw includes the identity as a possible permutation. Small permutation
    spaces are exhaustively enumerated instead of repeatedly sampled.
    """

    def __init__(
        self,
        first_day: int,
        last_day: int,
        block_days: int,
        n_permutations: int,
        seed: int,
    ) -> None:
        from itertools import permutations

        self.days = np.arange(first_day, last_day + 1, dtype=int)
        if len(self.days) == 0:
            raise ValueError("Calendar span must be nonempty.")
        self.block_days = block_days
        self.n_blocks = len(self.days) // block_days
        self.fixed_tail_days = len(self.days) % block_days
        self.n_possible = factorial(self.n_blocks)
        self.exhaustive = self.n_possible <= n_permutations + 1
        if self.exhaustive:
            orders = np.array(list(permutations(range(self.n_blocks))), dtype=int)
            # The original arrangement is added separately in the p formula.
            orders = orders[1:]
        else:
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, block_days, len(self.days)])
            )
            orders = rng.permuted(
                np.tile(np.arange(self.n_blocks), (n_permutations, 1)), axis=1
            )
        base = np.arange(len(self.days), dtype=np.int32)
        self.indices = np.tile(base, (len(orders), 1))
        if len(orders):
            self.indices[:, : self.n_blocks * block_days] = (
                orders[:, :, None] * block_days + np.arange(block_days)
            ).reshape(len(orders), -1)

    def dense(self, daily: pd.DataFrame, column: str) -> np.ndarray:
        lookup = daily.groupby("day")[column].mean()
        values = pd.to_numeric(lookup.reindex(self.days), errors="coerce")
        return values.where(np.isfinite(values)).to_numpy(float)


def spearman_rows(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tie-aware Spearman coefficients for batches with pairwise missingness."""
    y = np.atleast_2d(np.asarray(y, dtype=float))
    x = np.broadcast_to(np.asarray(x, dtype=float), y.shape)
    valid = np.isfinite(x) & np.isfinite(y)
    n = valid.sum(axis=1)
    rx = rankdata(np.where(valid, x, np.nan), axis=1, nan_policy="omit")
    ry = rankdata(np.where(valid, y, np.nan), axis=1, nan_policy="omit")
    center = (n[:, None] + 1) / 2
    rx = np.where(valid, rx - center, 0)
    ry = np.where(valid, ry - center, 0)
    numerator = (rx * ry).sum(axis=1)
    denominator = np.sqrt((rx**2).sum(axis=1) * (ry**2).sum(axis=1))
    rho = np.full(len(y), np.nan)
    np.divide(
        numerator, denominator, out=rho, where=(n >= MIN_PAIRS) & (denominator > 0)
    )
    return np.clip(rho, -1, 1), n


def window_means(
    values: np.ndarray,
    plan: CalendarBlocks,
    assigned_days: list[set[int]],
) -> np.ndarray:
    """Recompute the original window/coverage rules in every randomization."""
    values = np.atleast_2d(values)
    width = max((len(days) for days in assigned_days), default=0)
    indices = np.full((len(assigned_days), width), len(plan.days), dtype=int)
    required = np.array(
        [
            max(MIN_WINDOW_DAYS, int(np.ceil(MIN_WINDOW_COVERAGE * len(days))))
            for days in assigned_days
        ]
    )
    for row, days in enumerate(assigned_days):
        positions = np.array(sorted(days), dtype=int) - plan.days[0]
        positions = positions[(positions >= 0) & (positions < len(plan.days))]
        indices[row, : len(positions)] = positions
    padded = np.column_stack([values, np.full(len(values), np.nan)])
    windows = padded[:, indices]
    counts = np.isfinite(windows).sum(axis=2)
    means = np.full(counts.shape, np.nan)
    np.divide(
        np.nansum(windows, axis=2),
        counts,
        out=means,
        where=(counts >= required) & (counts > 0),
    )
    return means


def permutation_summary(
    observed: float,
    null: np.ndarray,
    plan: CalendarBlocks,
) -> dict:
    """Absolute-statistic two-sided p with +1 correction; never return zero.

    Undefined resamples are not replaced by independent-day tests. Conditional
    on the statistic being defined, require >=90% valid draws. Save counts so
    missingness-related failures cannot be mistaken for significant findings.
    """
    finite = np.isfinite(null)
    n_valid = int(finite.sum())
    tolerance = 1e-12 * max(1.0, abs(observed))
    n_extreme = int((np.abs(null[finite]) >= abs(observed) - tolerance).sum())
    status = "ok"
    if not np.isfinite(observed):
        status = "undefined_observed_statistic"
    elif plan.n_blocks < 2 or n_valid == 0:
        status = "insufficient_exchangeable_blocks"
    elif n_valid < 0.9 * len(null):
        status = "too_many_undefined_permutations"
    p = (n_extreme + 1) / (n_valid + 1) if status == "ok" else np.nan
    return {
        "resampling_method": BLOCK_METHOD,
        "block_days": plan.block_days,
        "calendar_start_day": int(plan.days[0]),
        "calendar_end_day": int(plan.days[-1]),
        "n_complete_blocks": plan.n_blocks,
        "fixed_tail_days": plan.fixed_tail_days,
        "n_permutations": len(null),
        "n_valid_permutations": n_valid,
        "n_extreme_permutations": n_extreme,
        "exhaustive_block_orders": plan.exhaustive,
        "p_calculation_floor": 1 / (n_valid + 1),
        "n_distinct_null_statistics": int(
            np.unique(np.round(null[finite], decimals=12)).size
        ),
        "p_value": p,
        "p_mc_standard_error": (
            0.0 if plan.exhaustive else float(np.sqrt(p * (1 - p) / (n_valid + 1)))
        ),
        "permutation_status": status,
    }


def spearman_block_test(
    plan: CalendarBlocks,
    source: np.ndarray,
    x: np.ndarray,
    assigned_days: list[set[int]] | None = None,
) -> tuple[dict, np.ndarray, np.ndarray]:
    transform = (
        (lambda matrix: matrix)
        if assigned_days is None
        else (lambda matrix: window_means(matrix, plan, assigned_days))
    )
    observed, n_observed = spearman_rows(x, transform(source[None, :]))
    null = np.full(len(plan.indices), np.nan)
    counts = np.zeros(len(plan.indices), dtype=int)
    for start in range(0, len(null), 256):
        stop = min(start + 256, len(null))
        null[start:stop], counts[start:stop] = spearman_rows(
            x, transform(source[plan.indices[start:stop]])
        )
    result = permutation_summary(float(observed[0]), null, plan)
    result.update(
        test=BLOCK_SPEARMAN_TEST,
        spearman_rho=float(observed[0]),
        n_pairs=int(n_observed[0]),
        null_n_pairs_min=int(counts.min()) if len(counts) else 0,
        null_n_pairs_max=int(counts.max()) if len(counts) else 0,
    )
    return result, null, counts


def mean_differences(
    values: np.ndarray,
    days: np.ndarray,
    response_day: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.atleast_2d(values)
    pre, response = values[:, days < 0], values[:, days >= response_day]
    n_pre = np.isfinite(pre).sum(axis=1)
    n_response = np.isfinite(response).sum(axis=1)
    means = []
    for phase, counts in ((pre, n_pre), (response, n_response)):
        mean = np.full(len(values), np.nan)
        np.divide(np.nansum(phase, axis=1), counts, out=mean, where=counts >= 3)
        means.append(mean)
    return means[1] - means[0], n_pre, n_response


def phase_block_test(
    plan: CalendarBlocks,
    source: np.ndarray,
    response_day: int,
) -> tuple[dict, pd.DataFrame]:
    source = source.copy()
    # Transition observations never enter the pool or the contrast, even after
    # resampling. Their calendar positions remain explicit missing slots.
    source[(plan.days >= 0) & (plan.days < response_day)] = np.nan
    observed, n_pre, n_response = mean_differences(source, plan.days, response_day)
    null = np.full(len(plan.indices), np.nan)
    null_pre, null_response = np.zeros(len(null), int), np.zeros(len(null), int)
    for start in range(0, len(null), 256):
        stop = min(start + 256, len(null))
        null[start:stop], null_pre[start:stop], null_response[start:stop] = (
            mean_differences(source[plan.indices[start:stop]], plan.days, response_day)
        )
    result = permutation_summary(float(observed[0]), null, plan)
    result.update(
        target="Pre-DBS vs response",
        variable="delta_r2",
        test=BLOCK_MEAN_TEST,
        pre_n=int(n_pre[0]),
        response_n=int(n_response[0]),
        response_start_day=response_day,
        pre_mean_observed=float(np.nanmean(source[plan.days < 0])),
        response_mean_observed=float(np.nanmean(source[plan.days >= response_day])),
        pre_sd_observed=float(np.nanstd(source[plan.days < 0], ddof=1)),
        response_sd_observed=float(
            np.nanstd(source[plan.days >= response_day], ddof=1)
        ),
        mean_difference_observed=float(observed[0]),
        pre_calendar_blocks=int(
            np.unique(
                np.flatnonzero(np.isfinite(source) & (plan.days < 0)) // plan.block_days
            ).size
        ),
        short_baseline_flag=bool(n_pre[0] < 4 * plan.block_days),
    )
    draws = pd.DataFrame(
        {
            "permutation": np.arange(1, len(null) + 1),
            "block_days": plan.block_days,
            "mean_difference": null,
            "pre_n": null_pre,
            "response_n": null_response,
        }
    )
    return result, draws


# P-value correction groups

POLICY_ID = "split_wearables_and_four_symptoms_per_hemisphere_bh_v7"
COMPATIBLE_CORRECTION_POLICIES = {
    POLICY_ID,
    "split_wearable_symptom_and_per_hemisphere_neural_bh_v6",
    "combined_wearable_symptom_and_per_hemisphere_neural_bh_v5",
}
CLINICAL_TARGETS = ("MADRS", "YMRS")
SELF_REPORT_TARGETS = ("PHQ-8", "ASRM")
SCORE_TARGETS = (*CLINICAL_TARGETS, *SELF_REPORT_TARGETS)
WEARABLE_SYMPTOM_SCOPES = ("wearable_clinical", "wearable_self_report")
SCOPES = {
    "symptom_neural": (
        "fdr_bh",
        "MADRS, YMRS, PHQ-8 and ASRM versus ΔR², per hemisphere",
    ),
    "phase_comparison": (
        "none",
        "Standalone pre-DBS versus response hypothesis, per hemisphere",
    ),
    "wearable_clinical": (
        "fdr_bh",
        "All tested wearable features versus MADRS and YMRS",
    ),
    "wearable_self_report": (
        "fdr_bh",
        "All tested wearable features versus PHQ-8 and ASRM",
    ),
    "exploratory_wearable_neural": (
        "fdr_bh",
        "All tested wearable features versus same-day ΔR², per hemisphere",
    ),
}


def adjusted_vector(p_values, method):
    """Count undefined planned tests conservatively as p=1; retain NA outputs."""
    if method not in {"none", "holm", "fdr_bh"}:
        raise ValueError(f"Unknown adjustment: {method}")
    values = np.asarray(p_values, dtype=float)
    finite = np.isfinite(values)
    if values.ndim != 1 or np.any((values[finite] < 0) | (values[finite] > 1)):
        raise ValueError("Use a vector of p values in [0, 1] or NA.")
    if method == "none":
        return np.where(finite, values, np.nan)
    working = np.where(finite, values, 1.0)
    order = np.argsort(working, kind="stable")
    ranked = working[order]
    if method == "holm":
        corrected = np.maximum.accumulate(ranked * np.arange(len(values), 0, -1))
    else:
        corrected = ranked * len(values) / np.arange(1, len(values) + 1)
        corrected = np.minimum.accumulate(corrected[::-1])[::-1]
    result = np.full(values.shape, np.nan)
    result[order] = np.clip(corrected, 0, 1)
    result[~finite] = np.nan
    return result


def scope_for(target, variable):
    if variable == "delta_r2":
        if target in SCORE_TARGETS:
            return "symptom_neural"
        if target == "Pre-DBS vs response":
            return "phase_comparison"
    elif target == "R²":
        return "exploratory_wearable_neural"
    elif target in CLINICAL_TARGETS:
        return "wearable_clinical"
    elif target in SELF_REPORT_TARGETS:
        return "wearable_self_report"
    raise ValueError(f"No correction scope for {target}/{variable}.")


def pending_adjustment(statistics):
    """Raw per-hemisphere stage cannot yet supply bilateral adjusted p values."""
    out = statistics.copy()
    out["correction_scope"] = [
        scope_for(t, v) for t, v in zip(out.target, out.variable)
    ]
    out["correction_method"] = out.correction_scope.map(lambda s: SCOPES[s][0])
    out["correction_n_tests"] = np.nan
    out["adjusted_p_value"] = np.nan
    out["significant_adjusted_0_05"] = False
    # Temporary compatibility only; final tables use method-neutral names.
    out["significant_fdr_0_05"] = False
    out["correction_status"] = "pending_bilateral_adjustment"
    return out


def _validate_bilateral(rows):
    keys = ["target", "variable", "hemisphere"]
    if set(rows.hemisphere) != {"right", "left"} or rows.duplicated(keys).any():
        raise ValueError("One distinct test per hypothesis and hemisphere required.")
    right = rows.loc[rows.hemisphere.eq("right")].set_index(["target", "variable"])
    left = rows.loc[rows.hemisphere.eq("left")].set_index(["target", "variable"])
    if set(right.index) != set(left.index):
        raise ValueError("The hemispheres do not contain the same tested hypotheses.")
    required = {
        (target, "delta_r2") for target in (*SCORE_TARGETS, "Pre-DBS vs response")
    }
    if not required <= set(right.index):
        raise ValueError("Missing a primary or secondary symptom/phase hypothesis.")
    right_features = set(
        right.loc[
            right.index.get_level_values("target") == "R²"
        ].index.get_level_values("variable")
    )
    if not right_features:
        raise ValueError("No tested wearable features found.")
    for target in SCORE_TARGETS:
        features = set(
            right.loc[
                right.index.get_level_values("target") == target
            ].index.get_level_values("variable")
        ) - {"delta_r2"}
        if features != right_features:
            raise ValueError("Every symptom outcome must retain all tested features.")


def correct_bilateral(statistics):
    """Correct each block-length sensitivity independently; never choose its p.

    Main inference uses the fixed primary length. A correction across a whole
    historical model/block/window search is NOT claimed by this policy.
    """
    required = {"target", "variable", "hemisphere", "block_days", "p_value"}
    if missing := required - set(statistics.columns):
        raise ValueError(f"Missing correction inputs: {sorted(missing)}")
    out = statistics.copy().reset_index(drop=True)
    out["correction_scope"] = [
        scope_for(t, v) for t, v in zip(out.target, out.variable)
    ]
    out["correction_method"] = out.correction_scope.map(lambda s: SCOPES[s][0])
    out["correction_n_tests"] = 0
    out["adjusted_p_value"] = np.nan
    summary = []
    for block_days, rows in out.groupby("block_days", sort=False):
        _validate_bilateral(rows)
        for scope, group in rows.groupby("correction_scope", sort=False):
            method, description = SCOPES[scope]
            if scope in {
                "symptom_neural",
                "phase_comparison",
                "exploratory_wearable_neural",
            }:
                for hemisphere, within in group.groupby("hemisphere", sort=False):
                    required_count = (
                        len(within)
                        if scope == "exploratory_wearable_neural"
                        else (1 if scope == "phase_comparison" else len(SCORE_TARGETS))
                    )
                    if len(within) != required_count:
                        raise ValueError(
                            f"{required_count} {scope} tests per hemisphere required."
                        )
                    out.loc[within.index, "adjusted_p_value"] = adjusted_vector(
                        within.p_value, method
                    )
                    out.loc[within.index, "correction_n_tests"] = len(within)
                    summary.append(
                        {
                            "block_days": block_days,
                            "correction_scope": scope,
                            "hemisphere": hemisphere,
                            "description": description,
                            "method": method,
                            "n_tests": len(within),
                            "n_saved_rows": len(within),
                        }
                    )
                continue
            if scope in WEARABLE_SYMPTOM_SCOPES:
                # Oura and symptom data do not depend on neural hemisphere.
                # Require identical observed statistics/settings before dedup.
                keys = ["target", "variable"]
                right = (
                    group.loc[group.hemisphere.eq("right")].set_index(keys).sort_index()
                )
                left = (
                    group.loc[group.hemisphere.eq("left")].set_index(keys).sort_index()
                )
                for column in (
                    "p_value",
                    "spearman_rho",
                    "n_pairs",
                    "seed",
                    "n_permutations",
                    "window_lo_days",
                    "window_hi_days",
                ):
                    if column in group and not np.allclose(
                        right[column].to_numpy(float),
                        left[column].to_numpy(float),
                        rtol=0,
                        atol=1e-12,
                        equal_nan=True,
                    ):
                        raise ValueError(
                            f"Shared wearable–symptom tests differ: {column}."
                        )
                adjusted = pd.Series(
                    adjusted_vector(right.p_value, method), index=right.index
                )
                values = [
                    adjusted.loc[(r.target, r.variable)] for r in group.itertuples()
                ]
                n_tests = len(right)
            else:
                values = adjusted_vector(group.p_value, method)
                n_tests = len(group)
            out.loc[group.index, "adjusted_p_value"] = values
            out.loc[group.index, "correction_n_tests"] = n_tests
            summary.append(
                {
                    "block_days": block_days,
                    "correction_scope": scope,
                    "hemisphere": "shared",
                    "description": description,
                    "method": method,
                    "n_tests": n_tests,
                    "n_saved_rows": len(group),
                }
            )
    out["significant_adjusted_0_05"] = out.adjusted_p_value.lt(0.05)
    out["correction_status"] = "complete"
    out = out.drop(columns="significant_fdr_0_05", errors="ignore")
    return out, pd.DataFrame(summary)


def sensitivity_summary(statistics):
    """Same scopes at each fixed sensitivity length, not a smallest-p search."""
    table = statistics.pivot(
        index=["target", "variable"], columns="block_days", values="adjusted_p_value"
    )
    significant = table.lt(0.05)
    table["significant_at_all_lengths"] = significant.all(axis=1)
    table["significance_changes_with_block_length"] = significant.any(
        axis=1
    ) & ~significant.all(axis=1)
    table.columns = [
        f"adjusted_p_{int(c)}_days" if isinstance(c, (int, np.integer)) else c
        for c in table.columns
    ]
    return table.reset_index()


# Observed associations and figure summaries

WINDOW_LO, WINDOW_HI = CLINICAL_WINDOW
MIN_DAILY_OBSERVATIONS = 30
MIN_UNIQUE_VALUES = 4

TARGETS = (*SCORE_TARGETS, "R²")
TARGET_ORDER = {target: index for index, target in enumerate(TARGETS)}

PRIMARY_SPECS = (
    {
        "construct": "sleep_efficiency",
        "label": "efficiency",
        "category": "Sleep",
        "exact": ("sleep_efficiency",),
    },
    {
        "construct": "sleep_duration",
        "label": "duration",
        "category": "Sleep",
        "exact": ("sleep_total_sleep_duration", "total_sleep_duration"),
    },
    {
        "construct": "sedentary_time",
        "label": "sedentary time",
        "category": "Activity",
        "exact": ("daily_activity_sedentary_time", "sedentary_time"),
    },
    {
        "construct": "steps",
        "label": "steps",
        "category": "Activity",
        "exact": ("daily_activity_steps", "steps"),
    },
    {
        "construct": "circadian_RA",
        "label": "RA",
        "category": "Circadian",
        "exact": ("circadian_RA",),
    },
    {
        "construct": "circadian_IS",
        "label": "IS",
        "category": "Circadian",
        "exact": ("circadian_IS",),
    },
    {
        "construct": "circadian_IV",
        "label": "IV",
        "category": "Circadian",
        "exact": ("circadian_IV",),
    },
)

# Outcome-independent secondary endpoints. Unknown Oura columns are never
# automatically admitted as association endpoints; nonwear is QC, not behavior.
SECONDARY_FEATURES = {
    "sleep_awake_time": ("awake time", "Sleep"),
    "sleep_light_sleep_duration": ("light sleep duration", "Sleep"),
    "sleep_deep_sleep_duration": ("deep sleep duration", "Sleep"),
    "sleep_rem_sleep_duration": ("REM duration", "Sleep"),
    "sleep_latency": ("sleep latency", "Sleep"),
    "daily_activity_average_met_minutes": ("average METs", "Activity"),
    "daily_activity_high_activity_met_minutes": ("high activity MET-min", "Activity"),
    "daily_activity_medium_activity_met_minutes": (
        "moderate activity MET-min",
        "Activity",
    ),
    "daily_activity_low_activity_met_minutes": ("low activity MET-min", "Activity"),
    "daily_activity_sedentary_met_minutes": ("sedentary MET-min", "Activity"),
    "daily_activity_resting_time": ("resting time", "Activity"),
    "sleep_average_heart_rate": ("sleep heart rate", "Physiology"),
    "sleep_average_hrv": ("sleep HRV", "Physiology"),
    "sleep_average_breath": ("respiratory rate", "Physiology"),
    "daily_spo2_spo2_percentage_average": ("SpO2", "Physiology"),
}


@dataclass(frozen=True)
class FeatureManifest:
    primary: pd.DataFrame
    full: pd.DataFrame


def _num(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce")


def _as_date(values: pd.Series) -> pd.Series:
    dates = pd.to_datetime(values, errors="coerce")
    if isinstance(dates.dtype, pd.DatetimeTZDtype):
        dates = dates.dt.tz_convert(None)
    return dates.dt.normalize()


def _norm(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def _stars(adjusted_p: float) -> str:
    if not np.isfinite(adjusted_p):
        return ""
    if adjusted_p < 0.001:
        return "***"
    if adjusted_p < 0.01:
        return "**"
    if adjusted_p < 0.05:
        return "*"
    return ""


def safe_spearman(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    """Describe observed pairs; p remains NA until calendar-block testing."""
    pairs = pd.DataFrame({"x": _num(x), "y": _num(y)}).dropna()
    n = len(pairs)

    if n < MIN_PAIRS or pairs["x"].nunique() < 2 or pairs["y"].nunique() < 2:
        return np.nan, np.nan, n

    rho, counts = spearman_rows(pairs["x"].to_numpy(float), pairs["y"].to_numpy(float))
    return float(rho[0]), np.nan, int(counts[0])


def load_behavior(
    results_dir: Path,
    patient_id: str,
    dbs_on_date: pd.Timestamp,
    config: dict | None = None,
) -> pd.DataFrame:
    path = results_dir / "misc" / "associations" / "daily_behavior.csv"
    behavior = pd.read_csv(path)

    required = {"patient_id", "Date"}
    missing = required - set(behavior.columns)
    if missing:
        raise ValueError(f"{path} is missing {sorted(missing)}")

    behavior["patient_id"] = behavior["patient_id"].astype(str)
    behavior["Date"] = _as_date(behavior["Date"])
    behavior = restrict_analysis_dates(behavior, "Date", config or {})
    behavior = (
        behavior[behavior["patient_id"].eq(patient_id)].dropna(subset=["Date"]).copy()
    )
    behavior["day"] = (behavior["Date"] - dbs_on_date).dt.days.astype(int)

    numeric = [c for c in behavior.columns if c not in {"patient_id", "Date"}]
    behavior[numeric] = behavior[numeric].apply(_num)

    return (
        behavior.groupby(["patient_id", "Date", "day"], as_index=False)
        .mean(numeric_only=True)
        .sort_values("day")
        .reset_index(drop=True)
    )


def load_delta_r2(
    results_dir: Path,
    patient_id: str,
    dbs_on_date: pd.Timestamp,
    hemisphere: str = "right",
    config: dict | None = None,
) -> pd.DataFrame:
    path = results_dir / "misc" / "neural" / "daily_predictability.csv"
    daily = pd.read_csv(path)
    if "hemisphere" in daily and not daily["hemisphere"].eq(hemisphere).all():
        raise ValueError(f"{path} contains a different hemisphere than {hemisphere}.")

    patient_col = next((c for c in ("patient_id", "Patient") if c in daily), None)
    date_col = next((c for c in ("date", "Date") if c in daily), None)
    value_col = next(
        (
            c
            for c in (
                f"delta_r2_{hemisphere}",
                f"delta_lfp_{hemisphere}_dayR2",
                f"lfp_{hemisphere}_delta_dayR2",
            )
            if c in daily
        ),
        None,
    )
    if patient_col is None or date_col is None or value_col is None:
        raise ValueError(
            f"{path} lacks a patient, date, or {hemisphere} delta-R² column."
        )

    daily[patient_col] = daily[patient_col].astype(str)
    daily = daily[daily[patient_col].eq(patient_id)].copy()
    daily["Date"] = _as_date(daily[date_col])
    daily = restrict_analysis_dates(daily, "Date", config or {})
    daily["day"] = (daily["Date"] - dbs_on_date).dt.days
    daily["delta_r2"] = _num(daily[value_col])

    return (
        daily[["Date", "day", "delta_r2"]]
        .dropna()
        .groupby(["Date", "day"], as_index=False)["delta_r2"]
        .mean()
        .sort_values("day")
        .reset_index(drop=True)
    )


def load_clinical_scores(
    results_dir: Path, patient_id: str, config: dict | None = None
) -> pd.DataFrame:
    path = results_dir / "misc" / "clinical" / "clinical_scores.csv"
    clinical = pd.read_csv(path)
    clinical, _ = apply_clinical_score_overrides(clinical, config or {})
    clinical = restrict_analysis_dates(clinical, "date", config or {})

    required = {
        "patient_id",
        "date",
        "days_since_dbs_on",
        "measure",
        "value",
    }
    missing = required - set(clinical.columns)
    if missing:
        raise ValueError(f"{path} is missing {sorted(missing)}")

    clinical["patient_id"] = clinical["patient_id"].astype(str)
    clinical["Date"] = _as_date(clinical["date"])
    clinical["day"] = _num(clinical["days_since_dbs_on"])
    clinical["target_value"] = _num(clinical["value"])

    measure = clinical["measure"].map(_norm)
    clinical["target"] = np.select(
        [
            measure.eq("madrs") | measure.str.contains("montgomery_asberg", na=False),
            measure.eq("ymrs") | measure.str.contains("young_mania", na=False),
        ],
        ["MADRS", "YMRS"],
        default=pd.NA,
    )

    clinical = (
        clinical[clinical["patient_id"].eq(patient_id)]
        .dropna(subset=["Date", "day", "target", "target_value"])
        .copy()
    )
    clinical["day"] = clinical["day"].astype(int)

    clinical = (
        clinical.groupby(
            ["patient_id", "Date", "day", "target"],
            as_index=False,
        )["target_value"]
        .mean()
        .sort_values(["day", "target"])
        .reset_index(drop=True)
    )
    if clinical.empty:
        raise ValueError(f"No MADRS or YMRS observations found for {patient_id}.")

    return clinical


def load_qualtrics_scores(
    results_dir: Path, patient_id: str, config: dict | None = None
) -> pd.DataFrame:
    """Load processed PHQ-8 and ASRM totals in the common score schema."""
    path = results_dir / "misc" / "qualtrics" / "qualtrics_scores.csv"
    scores = pd.read_csv(path)
    scores = restrict_analysis_dates(scores, "date", config or {})

    required = {
        "patient_id",
        "date",
        "days_since_dbs_on",
        "instrument",
        "value",
    }
    missing = required - set(scores.columns)
    if missing:
        raise ValueError(f"{path} is missing {sorted(missing)}")

    scores["patient_id"] = scores["patient_id"].astype(str)
    scores["Date"] = _as_date(scores["date"])
    scores["day"] = _num(scores["days_since_dbs_on"])
    scores["target"] = scores["instrument"].astype("string").str.strip()
    scores["target_value"] = _num(scores["value"])

    scores = scores[
        scores["patient_id"].eq(patient_id) & scores["target"].isin(("PHQ-8", "ASRM"))
    ].dropna(subset=["Date", "day", "target", "target_value"])
    scores["day"] = scores["day"].astype(int)

    scores = (
        scores.groupby(
            ["patient_id", "Date", "day", "target"],
            as_index=False,
        )["target_value"]
        .mean()
        .sort_values(["day", "target"])
        .reset_index(drop=True)
    )
    if scores.empty:
        raise ValueError(f"No PHQ-8 or ASRM observations found for {patient_id}.")

    return scores


def load_score_targets(
    results_dir: Path, patient_id: str, config: dict | None = None
) -> pd.DataFrame:
    """Combine clinical and Qualtrics outcomes without changing source labels."""
    clinical = load_clinical_scores(results_dir, patient_id, config)
    clinical["source"] = "Clinical"

    qualtrics = load_qualtrics_scores(results_dir, patient_id, config)
    qualtrics["source"] = "Qualtrics"

    return (
        pd.concat([clinical, qualtrics], ignore_index=True)
        .sort_values(["day", "target"])
        .reset_index(drop=True)
    )


def _feature_quality(behavior: pd.DataFrame, feature: str) -> tuple[bool, str]:
    values = _num(behavior[feature])
    if values.notna().sum() < MIN_DAILY_OBSERVATIONS:
        return False, "insufficient_observations"
    if values.nunique(dropna=True) < MIN_UNIQUE_VALUES:
        return False, "insufficient_unique_values"
    return True, "valid"


def _resolve_primary_feature(columns: Iterable[str], spec: dict) -> str | None:
    """Resolve only explicitly named equivalents of the same measurement."""
    by_key = {_norm(column): column for column in columns}
    for candidate in spec.get("exact", ()):
        if _norm(candidate) in by_key:
            return by_key[_norm(candidate)]
    return None


def _candidate_full_features(behavior: pd.DataFrame) -> list[str]:
    return [
        column
        for column in SECONDARY_FEATURES
        if column in behavior and _feature_quality(behavior, column)[0]
    ]


def _feature_category(feature: str) -> str:
    for spec in PRIMARY_SPECS:
        if feature in spec["exact"]:
            return spec["category"]
    return SECONDARY_FEATURES[feature][1]


def build_feature_manifest(behavior: pd.DataFrame) -> FeatureManifest:
    primary_rows: list[dict] = []
    primary_features: list[str] = []

    for order, spec in enumerate(PRIMARY_SPECS):
        feature = _resolve_primary_feature(behavior.columns, spec)
        if feature is None:
            raise ValueError(
                f"Could not resolve primary construct: {spec['construct']}"
            )

        valid, reason = _feature_quality(behavior, feature)
        if not valid:
            raise ValueError(f"Primary feature {feature} is invalid: {reason}")

        primary_features.append(feature)
        primary_rows.append(
            {
                "feature_order": order,
                "construct": spec["construct"],
                "variable": feature,
                "display_label": spec["label"],
                "category": spec["category"],
            }
        )

    primary = pd.DataFrame(primary_rows)
    primary_lookup = primary.set_index("variable")

    candidates = list(
        dict.fromkeys([*primary_features, *_candidate_full_features(behavior)])
    )
    category_order = {"Sleep": 0, "Activity": 1, "Circadian": 2, "Physiology": 3}
    full_features = sorted(
        candidates,
        key=lambda feature: (
            category_order[_feature_category(feature)],
            (
                int(primary_lookup.loc[feature, "feature_order"])
                if feature in primary_lookup.index
                else 999
            ),
            _norm(feature),
        ),
    )

    full_rows = []
    for order, feature in enumerate(full_features):
        if feature in primary_lookup.index:
            row = primary_lookup.loc[feature]
            construct = row["construct"]
            display_label = row["display_label"]
            category = row["category"]
            is_primary = True
        else:
            construct = ""
            display_label = SECONDARY_FEATURES[feature][0]
            category = _feature_category(feature)
            is_primary = False

        full_rows.append(
            {
                "feature_order": order,
                "construct": construct,
                "variable": feature,
                "display_label": display_label,
                "category": category,
                "primary": is_primary,
            }
        )

    return FeatureManifest(primary=primary, full=pd.DataFrame(full_rows))


def assign_nonoverlapping_days(
    anchor_days: Iterable[int],
) -> dict[int, set[int]]:
    assignments: dict[int, set[int]] = {}
    used_days: set[int] = set()

    for anchor in sorted({int(day) for day in anchor_days if pd.notna(day)}):
        candidates = set(range(anchor + WINDOW_LO, anchor + WINDOW_HI))
        assignments[anchor] = candidates - used_days
        used_days.update(assignments[anchor])

    return assignments


def build_score_window_assignments(
    scores: pd.DataFrame,
) -> tuple[dict[str, dict[int, set[int]]], dict[str, str]]:
    """Keep clinical assignments and give each self-report its full prior week.

    MADRS and YMRS retain the existing shared clinical-date assignments. PHQ-8
    and ASRM use complete seven-day windows even when assessments are less
    than a week apart. Self-report dates never alter clinical assignments.
    """
    assignments: dict[str, dict[int, set[int]]] = {}
    target_group: dict[str, str] = {}

    clinical = scores[scores["target"].isin(("MADRS", "YMRS"))]
    assignments["Clinical"] = assign_nonoverlapping_days(clinical["day"])
    for target in ("MADRS", "YMRS"):
        if target in scores["target"].values:
            target_group[target] = "Clinical"

    for target in ("PHQ-8", "ASRM"):
        target_scores = scores[scores["target"].eq(target)]
        if target_scores.empty:
            continue
        lo, hi = score_window(target)
        assignments[target] = {
            int(anchor): set(range(int(anchor) + lo, int(anchor) + hi))
            for anchor in sorted(target_scores["day"].dropna().unique())
        }
        target_group[target] = target

    missing = set(scores["target"].dropna().astype(str)) - set(target_group)
    if missing:
        raise ValueError(f"No window-assignment rule for targets: {sorted(missing)}")

    return assignments, target_group


def build_window_audit(
    assignments: dict[str, dict[int, set[int]]],
    patient_id: str,
    dbs_on_date: pd.Timestamp,
) -> pd.DataFrame:
    rows = [
        {
            "patient": patient_id,
            "assignment_group": assignment_group,
            "anchor_day": anchor,
            "anchor_date": dbs_on_date + pd.Timedelta(days=anchor),
            "candidate_day": day,
            "candidate_date": dbs_on_date + pd.Timedelta(days=day),
            "assigned": day in assigned,
            "excluded_due_to_overlap": day not in assigned,
            "window_lo_days": score_window(assignment_group)[0],
            "window_hi_days": score_window(assignment_group)[1],
        }
        for assignment_group, group_assignments in assignments.items()
        for anchor, assigned in sorted(group_assignments.items())
        for day in range(
            anchor + score_window(assignment_group)[0],
            anchor + score_window(assignment_group)[1],
        )
    ]
    audit = pd.DataFrame(rows)

    if not audit.empty:
        reused = (
            audit.loc[audit["assigned"] & audit["assignment_group"].eq("Clinical")]
            .groupby("assignment_group")["candidate_day"]
            .value_counts()
        )
        if reused.gt(1).any():
            raise AssertionError(
                "A day was assigned to multiple clinical assessment windows."
            )

    return audit


def aggregate_window(
    scores: pd.DataFrame,
    daily: pd.DataFrame,
    value_column: str,
    assignments: dict[str, dict[int, set[int]]],
    target_group: dict[str, str],
) -> pd.DataFrame:
    lookup = daily[["day", value_column]].dropna().groupby("day")[value_column].mean()

    rows = []
    for score in scores.itertuples(index=False):
        assignment_group = target_group[str(score.target)]
        assigned_days = sorted(assignments[assignment_group].get(int(score.day), set()))
        values = _num(lookup.reindex(assigned_days)).dropna()
        required_days = max(
            MIN_WINDOW_DAYS, int(np.ceil(MIN_WINDOW_COVERAGE * len(assigned_days)))
        )

        rows.append(
            {
                "Date": score.Date,
                "day": int(score.day),
                "target": score.target,
                "target_source": score.source,
                "target_value": score.target_value,
                "assignment_group": assignment_group,
                "window_value": (
                    float(values.mean()) if len(values) >= required_days else np.nan
                ),
                "n_assigned_days": len(assigned_days),
                "n_valid_days": len(values),
                "n_required_days": required_days,
                "window_lo_days": score_window(str(score.target))[0],
                "window_hi_days": score_window(str(score.target))[1],
            }
        )

    return pd.DataFrame(rows)


def association_row(
    *,
    target: str,
    target_source: str,
    variable: str,
    variable_source: str,
    definition: str,
    x: pd.Series,
    y: pd.Series,
    mean_valid_days: float | None = None,
) -> dict:
    rho, p_value, n = safe_spearman(x, y)
    return {
        "target": target,
        "target_source": target_source,
        "variable": variable,
        "variable_source": variable_source,
        "association_definition": definition,
        "window_lo_days": score_window(target)[0],
        "window_hi_days": score_window(target)[1],
        "n_pairs": n,
        "mean_valid_window_days": mean_valid_days,
        "spearman_rho": rho,
        "p_value": p_value,
    }


def compute_behavior_associations(
    *,
    behavior: pd.DataFrame,
    delta_r2: pd.DataFrame,
    scores: pd.DataFrame,
    features: list[str],
    assignments: dict[str, dict[int, set[int]]],
    target_group: dict[str, str],
    patient_id: str,
) -> pd.DataFrame:
    rows: list[dict] = []

    for feature in features:
        daily_feature = (
            behavior[["Date", "day", feature]]
            .dropna()
            .groupby(["Date", "day"], as_index=False)[feature]
            .mean()
        )

        same_day = delta_r2.merge(
            daily_feature,
            on=["Date", "day"],
            how="inner",
            validate="one_to_one",
        ).dropna(subset=["delta_r2", feature])
        rows.append(
            association_row(
                target="R²",
                target_source="LFP",
                variable=feature,
                variable_source="Oura",
                definition="same-day delta R² versus behavior",
                x=same_day["delta_r2"],
                y=same_day[feature],
            )
        )

        windowed = aggregate_window(
            scores,
            daily_feature,
            feature,
            assignments,
            target_group,
        )
        for target, target_rows in windowed.groupby("target", sort=False):
            rows.append(
                association_row(
                    target=target,
                    target_source=str(target_rows["target_source"].iloc[0]),
                    variable=feature,
                    variable_source="Oura",
                    definition=(
                        f"score versus mean behavior over "
                        f"{score_window_description(str(target))}"
                    ),
                    x=target_rows["target_value"],
                    y=target_rows["window_value"],
                    mean_valid_days=float(target_rows["n_valid_days"].mean()),
                )
            )

    return pd.DataFrame(rows)


def compute_score_delta_r2(
    *,
    scores: pd.DataFrame,
    delta_r2: pd.DataFrame,
    assignments: dict[str, dict[int, set[int]]],
    target_group: dict[str, str],
    patient_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute score versus window-averaged ΔR² pairs and statistics."""
    pairs = aggregate_window(
        scores,
        delta_r2,
        "delta_r2",
        assignments,
        target_group,
    ).rename(columns={"window_value": "delta_r2_window_mean"})

    rows = []
    for target, target_rows in pairs.groupby("target", sort=False):
        rows.append(
            association_row(
                target=target,
                target_source=str(target_rows["target_source"].iloc[0]),
                variable="delta_r2",
                variable_source="LFP",
                definition=(
                    f"score versus mean delta R² over "
                    f"{score_window_description(str(target))}"
                ),
                x=target_rows["target_value"],
                y=target_rows["delta_r2_window_mean"],
                mean_valid_days=float(target_rows["n_valid_days"].mean()),
            )
        )

    pairs.insert(0, "patient", patient_id)
    return pd.DataFrame(rows), pairs


def sort_statistics(
    statistics: pd.DataFrame,
    feature_order: dict[str, int],
) -> pd.DataFrame:
    out = statistics.copy()
    out["feature_order"] = out["variable"].map(feature_order)
    out["_target_order"] = out["target"].map(TARGET_ORDER).fillna(99)
    return (
        out.sort_values(
            ["_target_order", "feature_order", "variable"],
            na_position="last",
        )
        .drop(columns="_target_order")
        .reset_index(drop=True)
    )


def plot_full_association_heatmap(
    statistics: pd.DataFrame,
    manifest: pd.DataFrame,
    score_r2_statistics: pd.DataFrame,
    score_r2_pairs: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Plot the MADRS–ΔR² association beside the full behavior heatmap."""
    manifest = manifest.sort_values("feature_order").reset_index(drop=True)
    features = manifest["variable"].tolist()
    labels = manifest.set_index("variable")["display_label"].to_dict()

    rho = statistics.pivot(
        index="target",
        columns="variable",
        values="spearman_rho",
    ).reindex(index=TARGETS, columns=features)
    adjusted_p = statistics.pivot(
        index="target",
        columns="variable",
        values="adjusted_p_value",
    ).reindex(index=TARGETS, columns=features)

    width = max(9.0, 0.34 * len(features) + 3.6)
    figure = plt.figure(figsize=(width, 3.8))
    grid = figure.add_gridspec(
        1,
        3,
        width_ratios=(1.15, max(3.0, 0.34 * len(features)), 0.10),
        left=0.06,
        right=0.97,
        top=0.84,
        bottom=0.48,
        wspace=0.35,
    )

    regression_ax = figure.add_subplot(grid[0, 0])
    heatmap_ax = figure.add_subplot(grid[0, 1])
    colorbar_ax = figure.add_subplot(grid[0, 2])

    # --------------------------------------------------------
    # MADRS versus mean ΔR² over the analysis window
    # --------------------------------------------------------
    pairs = score_r2_pairs[score_r2_pairs["target"].eq("MADRS")].dropna(
        subset=["target_value", "delta_r2_window_mean"]
    )

    result = score_r2_statistics[score_r2_statistics["target"].eq("MADRS")]

    if len(result) != 1:
        raise ValueError("Expected exactly one MADRS-versus-ΔR² statistics row.")

    regression_rho = float(result.iloc[0]["spearman_rho"])
    regression_p = float(result.iloc[0]["adjusted_p_value"])

    x = pairs["target_value"].to_numpy(float)
    y = pairs["delta_r2_window_mean"].to_numpy(float)

    regression_ax.scatter(
        x,
        y,
        s=18,
        color="0.25",
        linewidths=0,
    )

    if len(x) >= 2 and len(np.unique(x)) >= 2:
        slope, intercept = np.polyfit(x, y, 1)
        line_x = np.linspace(x.min(), x.max(), 100)
        regression_ax.plot(
            line_x,
            slope * line_x + intercept,
            color="black",
            linewidth=0.9,
        )

    regression_stat = (
        f"ρ={regression_rho:.2f}{_stars(regression_p)}"
        if np.isfinite(regression_rho)
        else "ρ=NA"
    )

    regression_ax.set_title(
        f"MADRS vs mean ΔR²\n{regression_stat}",
        fontsize=8,
        pad=3,
    )
    regression_ax.set_xlabel("MADRS", fontsize=8)
    regression_ax.set_ylabel("Mean ΔR²", fontsize=8)
    regression_ax.set_box_aspect(1)
    regression_ax.tick_params(labelsize=7, length=2)
    regression_ax.grid(False)

    # --------------------------------------------------------
    # Full behavioral association heatmap
    # --------------------------------------------------------
    image = heatmap_ax.imshow(
        rho.to_numpy(float),
        vmin=-1,
        vmax=1,
        cmap="coolwarm",
        aspect="auto",
        interpolation="nearest",
    )

    heatmap_ax.set_xticks(np.arange(len(features)))
    heatmap_ax.set_xticklabels(
        [labels.get(feature, feature) for feature in features],
        rotation=65,
        ha="right",
        rotation_mode="anchor",
        fontsize=7,
    )
    heatmap_ax.set_yticks(np.arange(len(TARGETS)))
    heatmap_ax.set_yticklabels(TARGETS, fontsize=8)

    heatmap_ax.set_xticks(
        np.arange(-0.5, len(features), 1),
        minor=True,
    )
    heatmap_ax.set_yticks(
        np.arange(-0.5, len(TARGETS), 1),
        minor=True,
    )
    heatmap_ax.grid(
        which="minor",
        color="white",
        linewidth=0.4,
    )
    heatmap_ax.tick_params(
        which="minor",
        bottom=False,
        left=False,
    )

    for row, column in np.ndindex(adjusted_p.shape):
        stars = _stars(adjusted_p.iat[row, column])
        if stars:
            heatmap_ax.text(
                column,
                row,
                stars,
                ha="center",
                va="center",
                fontsize=7,
                fontweight="bold",
            )

    categories = manifest["category"].astype(str).tolist()
    start = 0

    for index in range(1, len(categories) + 1):
        if index == len(categories) or categories[index] != categories[start]:
            heatmap_ax.axvline(
                start - 0.5,
                color="black",
                linewidth=0.7,
            )
            heatmap_ax.axvline(
                index - 0.5,
                color="black",
                linewidth=0.7,
            )
            heatmap_ax.text(
                (start + index - 1) / 2,
                -0.8,
                categories[start],
                ha="center",
                va="bottom",
                fontsize=8,
                clip_on=False,
            )
            start = index

    heatmap_ax.axhline(
        1.5,
        color="black",
        linewidth=0.7,
    )

    colorbar = figure.colorbar(
        image,
        cax=colorbar_ax,
        ticks=[-1, 0, 1],
    )
    colorbar.set_label(
        "Spearman ρ",
        rotation=270,
        labelpad=10,
        fontsize=8,
    )
    colorbar.ax.tick_params(labelsize=7)

    figure.suptitle(
        (
            "Figure 2 association analysis: "
            f"{-WINDOW_LO}-to-{-WINDOW_HI}-day pre-assessment window"
        ),
        fontsize=10,
        y=0.96,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, format="svg")
    plt.close(figure)

    return output_path


def run_associations(
    config_path: str | Path = "config.yaml",
    *,
    permutation_config: PermutationConfig | None = None,
) -> pd.DataFrame:
    """Compute the fixed main analysis; bilateral FDR is finalized separately."""
    config = load_config(config_path)
    settings = permutation_config or PermutationConfig.from_config(config)
    if settings.block_days != 7:
        raise ValueError("The main analysis is fixed to 7-day blocks.")
    response_definition = clinical_response(config)
    response_day = response_definition["response_start_day"]
    hemisphere = selected_hemisphere(config)
    patient_id = str(config["patient_id"])
    _, dbs_on_date = load_study_dates(config, patient_id)
    results_dir = misc_dir(config)
    output_dir = results_dir / "misc" / "associations" / ASSOCIATION_DIRECTORY
    output_dir.mkdir(parents=True, exist_ok=True)

    behavior = load_behavior(results_dir, patient_id, dbs_on_date, config)
    delta_r2 = load_delta_r2(results_dir, patient_id, dbs_on_date, hemisphere, config)
    scores = load_score_targets(results_dir, patient_id, config)
    manifest = build_feature_manifest(behavior)

    primary_features = manifest.primary["variable"].tolist()
    full_features = manifest.full["variable"].tolist()
    assignments, target_group = build_score_window_assignments(scores)
    audit = build_window_audit(assignments, patient_id, dbs_on_date)

    behavior_stats = compute_behavior_associations(
        behavior=behavior,
        delta_r2=delta_r2,
        scores=scores,
        features=full_features,
        assignments=assignments,
        target_group=target_group,
        patient_id=patient_id,
    )
    score_r2_stats, score_r2_pairs = compute_score_delta_r2(
        scores=scores,
        delta_r2=delta_r2,
        assignments=assignments,
        target_group=target_group,
        patient_id=patient_id,
    )
    permutations, null_arrays, phase_draws, temporal = compute_block_statistics(
        behavior=behavior,
        delta_r2=delta_r2,
        scores=scores,
        assignments=assignments,
        target_group=target_group,
        observed_statistics=pd.concat(
            [behavior_stats, score_r2_stats], ignore_index=True
        ),
        response_day=response_day,
        config=settings,
        include_phase=True,
    )
    # Preserve raw p values until both hemisphere tables have been validated.
    permutations = pd.concat(
        [
            pending_adjustment(rows)
            for _, rows in permutations.groupby("block_days", sort=False)
        ],
        ignore_index=True,
    )
    permutations["hemisphere"] = hemisphere
    permutations["is_primary_block_length"] = permutations.block_days.eq(
        settings.block_days
    )
    sensitivity = permutations.pivot(
        index=["target", "variable"], columns="block_days", values="adjusted_p_value"
    )
    significance = sensitivity.lt(0.05)
    sensitivity["significant_at_all_lengths"] = significance.all(axis=1)
    sensitivity["significance_changes_with_block_length"] = significance.any(
        axis=1
    ) & ~significance.all(axis=1)
    sensitivity.columns = [
        f"adjusted_p_{column}_days" if isinstance(column, int) else column
        for column in sensitivity.columns
    ]
    sensitivity = sensitivity.reset_index()
    sensitivity["hemisphere"] = hemisphere
    combined = permutations.loc[permutations.is_primary_block_length].copy()
    phase_columns = {
        "pre_n",
        "response_n",
        "response_start_day",
        "pre_mean_observed",
        "response_mean_observed",
        "pre_sd_observed",
        "response_sd_observed",
        "mean_difference_observed",
        "pre_calendar_blocks",
        "short_baseline_flag",
    }
    association_columns = [column for column in combined if column not in phase_columns]
    behavior_stats = combined.loc[
        combined["variable"].ne("delta_r2"), association_columns
    ].copy()
    score_r2_stats = combined.loc[
        combined["variable"].eq("delta_r2") & combined["target"].isin(SCORE_TARGETS),
        association_columns,
    ].copy()
    pre_post = combined.loc[combined["target"].eq("Pre-DBS vs response")].copy()
    pre_post[["pre_n", "response_n", "response_start_day"]] = pre_post[
        ["pre_n", "response_n", "response_start_day"]
    ].astype(int)
    pre_post["hemisphere"] = hemisphere
    phase_draws["hemisphere"] = hemisphere
    temporal["hemisphere"] = hemisphere

    full_order = manifest.full.set_index("variable")["feature_order"].to_dict()
    full_statistics = sort_statistics(
        pd.concat([behavior_stats, score_r2_stats], ignore_index=True),
        full_order,
    )
    full_statistics["feature_set"] = "full"
    full_statistics["n_pairs"] = full_statistics["n_pairs"].astype(int)
    full_statistics["hemisphere"] = hemisphere
    score_r2_pairs["hemisphere"] = hemisphere
    audit["hemisphere"] = hemisphere

    primary_statistics = full_statistics[
        full_statistics["variable"].isin([*primary_features, "delta_r2"])
    ].copy()
    primary_order = manifest.primary.set_index("variable")["feature_order"].to_dict()
    primary_statistics = sort_statistics(primary_statistics, primary_order)
    primary_statistics["feature_set"] = "primary"

    paths = {
        "audit": output_dir / "window_assignments.csv",
        "primary_features": output_dir / "features_primary.csv",
        "full_features": output_dir / "features_full.csv",
        "primary_stats": output_dir / "associations_primary.csv",
        "full_stats": output_dir / "associations_full.csv",
        "score_r2_pairs": output_dir / "score_delta_r2_pairs.csv",
        "pre_post": output_dir / "pre_post_statistics.csv",
        "permutation_stats": output_dir / "permutation_statistics.csv",
        "sensitivity": output_dir / "permutation_sensitivity_summary.csv",
        "permutation_null": output_dir / "permutation_null_distributions.npz",
        "phase_permutations": output_dir / "pre_post_permutation_distribution.csv",
        "temporal_diagnostics": output_dir / "temporal_dependence.csv",
        "heatmap": output_dir / "associations_full.svg",
        "metadata": output_dir / "analysis_metadata.json",
    }

    audit.to_csv(paths["audit"], index=False)
    manifest.primary.to_csv(paths["primary_features"], index=False)
    manifest.full.to_csv(paths["full_features"], index=False)
    primary_statistics.to_csv(paths["primary_stats"], index=False)
    full_statistics.to_csv(paths["full_stats"], index=False)
    score_r2_pairs.to_csv(paths["score_r2_pairs"], index=False)
    pre_post.to_csv(paths["pre_post"], index=False)
    permutations.to_csv(paths["permutation_stats"], index=False)
    sensitivity.to_csv(paths["sensitivity"], index=False)
    np.savez_compressed(paths["permutation_null"], **null_arrays)
    phase_draws.to_csv(paths["phase_permutations"], index=False)
    temporal.to_csv(paths["temporal_diagnostics"], index=False)
    phase_metadata = {
        "test": BLOCK_MEAN_TEST,
        "statistic": "arithmetic response-minus-pre-DBS mean difference",
        "response_start_day": response_day,
        "response_start_date": (dbs_on_date + pd.Timedelta(days=response_day))
        .date()
        .isoformat(),
        "response_start_inclusive": True,
        "response_definition": response_definition,
        "phase_definition": (
            "automatically derived ≥50% MADRS reduction at two consecutive "
            "assessments; "
            "not daily symptom-state inference"
        ),
        "phase_summary": "arithmetic mean and sample standard deviation (ddof=1)",
        "transition_values_in_permutation_pool": False,
        "short_baseline_flag": bool(pre_post.iloc[0].short_baseline_flag),
        "pre_calendar_blocks": int(pre_post.iloc[0].pre_calendar_blocks),
        "confidence_intervals": "not estimated by this permutation test",
        "phase_permutations_computed": True,
    }
    paths["metadata"].write_text(
        json.dumps(
            {
                "hemisphere": hemisphere,
                "analysis_role": "primary",
                "analysis_scope": analysis_scope_metadata(config),
                "observed_data_end_dates": {
                    "behavior": behavior.Date.max().date().isoformat(),
                    "neural": delta_r2.Date.max().date().isoformat(),
                    "clinical": scores.loc[scores.source.eq("Clinical"), "Date"]
                    .max()
                    .date()
                    .isoformat(),
                    "self_report": scores.loc[scores.source.eq("Qualtrics"), "Date"]
                    .max()
                    .date()
                    .isoformat(),
                },
                "reference_primary_block_days": PermutationConfig.from_config(
                    config
                ).block_days,
                "n_retained_behavioral_features": len(full_features),
                "n_behavioral_tests": len(behavior_stats),
                "fdr_scope": "pending_question_defined_bilateral_correction",
                "correction_status": "pending_bilateral_adjustment",
                "correction_policy": {
                    "id": POLICY_ID,
                    "status": "pending_bilateral_adjustment",
                },
                "n_total_tests": len(combined),
                "n_valid_tests": int(combined["p_value"].notna().sum()),
                "assessment_windows": {
                    "MADRS": list(CLINICAL_WINDOW),
                    "YMRS": list(CLINICAL_WINDOW),
                    "PHQ-8": list(SELF_REPORT_WINDOW),
                    "ASRM": list(SELF_REPORT_WINDOW),
                },
                "clinical_window_provenance": {
                    "current_window": list(CLINICAL_WINDOW),
                    "previous_main_window": [-17, -3],
                    "selected_after_window_sensitivity_analysis": True,
                    "travel_dates_available": False,
                    "interpretation": (
                        "fixed pre-assessment buffer, not actual travel masking"
                    ),
                },
                "self_report_windows_may_overlap": True,
                "feature_selection": "fixed_named_registry",
                "selection_uses_score_associations": False,
                "minimum_daily_observations": MIN_DAILY_OBSERVATIONS,
                "minimum_unique_values": MIN_UNIQUE_VALUES,
                "minimum_valid_window_days": MIN_WINDOW_DAYS,
                "minimum_valid_window_fraction": MIN_WINDOW_COVERAGE,
                "circadian_coverage": {
                    **asdict(CircadianConfig()),
                    "incomplete_day_policy": "exclude_day_not_window",
                    "requires_complete_retained_days": True,
                },
                "permutation_testing": {
                    **asdict(settings),
                    "method": "calendar_block_shuffle",
                    "applies_to": "correlations and phase comparison",
                    "within_block_order_preserved": True,
                    "missingness_moves_with_values": True,
                    "calendar_gaps_compressed": False,
                    "assessment_windows_recomputed_each_permutation": True,
                    "final_incomplete_block": "fixed, not discarded or padded",
                    "two_sided_p": (
                        "(1 + count(abs(null) >= abs(observed))) / (1 + valid draws)"
                    ),
                    "minimum_valid_draw_fraction": 0.9,
                    "null": "whole-trajectory calendar blocks exchangeable under null",
                    "detrending_or_phase_conditioning": False,
                    "sensitivity_p_values": (
                        "FDR adjusted separately at each block length; "
                        "primary length fixed in config"
                    ),
                    "n_invalid_primary_tests": int(combined.p_value.isna().sum()),
                    "n_tests_changing_significance_with_block_length": int(
                        sensitivity.significance_changes_with_block_length.sum()
                    ),
                    "n_trend_screen_flags": int(
                        temporal.groupby("variable").trend_screen_flag.first().sum()
                    ),
                },
                "pre_post_comparison": phase_metadata,
                "inference": (
                    "exploratory approximate block randomization; preserves "
                    "within-block dependence but assumes exchangeable blocks. "
                    "Shared trends, unequal "
                    "phase variances, long-range dependence and a short baseline may "
                    "invalidate calibration. "
                    "The same block design is used for all main comparisons; "
                    "this does not establish exchangeability. "
                    "Not an exact or causal treatment test."
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    plot_full_association_heatmap(
        statistics=behavior_stats,
        manifest=manifest.full,
        score_r2_statistics=score_r2_stats,
        score_r2_pairs=score_r2_pairs,
        output_path=paths["heatmap"],
    )

    for path in paths.values():
        print(f"[saved] {path}")

    return primary_statistics


# Permuted associations and diagnostics


def temporal_diagnostics(daily: pd.DataFrame, column: str) -> pd.DataFrame:
    """Descriptive calendar-lag dependence/trend; not extra significance tests."""
    series = daily.groupby("day")[column].mean()
    series = series.reindex(range(int(series.index.min()), int(series.index.max()) + 1))
    values = series.to_numpy(float)
    finite = np.isfinite(values)
    trend = pd.Series(values[finite]).corr(
        pd.Series(series.index.to_numpy()[finite]), method="spearman"
    )
    rows = []
    for lag in range(1, 29):
        x, y = values[:-lag], values[lag:]
        valid = np.isfinite(x) & np.isfinite(y)
        correlation = (
            float(np.corrcoef(x[valid], y[valid])[0, 1])
            if valid.sum() >= 4 and np.std(x[valid]) > 0 and np.std(y[valid]) > 0
            else np.nan
        )
        rows.append(
            {
                "variable": column,
                "lag_days": lag,
                "n_pairs": int(valid.sum()),
                "correlation": correlation,
                "rho_with_calendar_day": trend,
                "trend_screen_flag": bool(np.isfinite(trend) and abs(trend) > 0.3),
            }
        )
    return pd.DataFrame(rows)


def compute_block_statistics(
    *,
    behavior: pd.DataFrame,
    delta_r2: pd.DataFrame,
    scores: pd.DataFrame,
    assignments: dict,
    target_group: dict,
    observed_statistics: pd.DataFrame,
    response_day: int,
    config: PermutationConfig,
    include_phase: bool = True,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame, pd.DataFrame]:
    """Recompute windows, ranks, valid-pair counts and p in every permutation.

    Assessment dates/scores and phase boundaries stay fixed. Full-trajectory
    associations are preserved: this does not silently detrend or change them
    to within-phase associations. The stationarity/block-exchangeability
    assumption and shared-treatment-trend limitation are explicit in metadata.
    """
    features = (
        observed_statistics.loc[observed_statistics.variable.ne("delta_r2"), "variable"]
        .drop_duplicates()
        .tolist()
    )
    lookup = observed_statistics.set_index(["target", "variable"])
    score_groups = {
        target: rows for target, rows in scores.groupby("target", sort=False)
    }
    output, null_arrays, phase_draws = [], {}, []
    diagnostics = [temporal_diagnostics(behavior, feature) for feature in features]
    diagnostics.append(temporal_diagnostics(delta_r2, "delta_r2"))
    for length in config.block_lengths:
        wearable_plan = CalendarBlocks(
            int(behavior.day.min()),
            int(behavior.day.max()),
            length,
            config.n_permutations,
            config.seed,
        )
        neural_plan = CalendarBlocks(
            int(delta_r2.day.min()),
            int(delta_r2.day.max()),
            length,
            config.n_permutations,
            config.seed,
        )
        fixed_daily_r2 = wearable_plan.dense(delta_r2, "delta_r2")
        index = 0

        def add_result(target, variable, plan, source, x, windows=None):
            nonlocal index
            result, null, counts = spearman_block_test(plan, source, x, windows)
            original = lookup.loc[(target, variable)].to_dict()
            if result["n_pairs"] != int(original["n_pairs"]) or not np.isclose(
                result["spearman_rho"],
                original["spearman_rho"],
                rtol=0,
                atol=1e-12,
                equal_nan=True,
            ):
                raise AssertionError(
                    f"Observed association changed: {target}/{variable}"
                )
            key = f"block_{length}_test_{index}"
            null_arrays[key + "_statistic"] = null
            null_arrays[key + "_n_pairs"] = counts.astype(np.int32)
            output.append(
                {
                    **original,
                    **result,
                    "target": target,
                    "variable": variable,
                    "permuted_variable": variable,
                    "seed": config.seed,
                    "null_array_key": key,
                }
            )
            index += 1

        def add_scores(variable, plan, source):
            for target, rows in score_groups.items():
                windows = [
                    assignments[target_group[target]].get(int(day), set())
                    for day in rows.day
                ]
                add_result(
                    target,
                    variable,
                    plan,
                    source,
                    rows.target_value.to_numpy(float),
                    windows,
                )

        for feature in features:
            source = wearable_plan.dense(behavior, feature)
            add_result("R²", feature, wearable_plan, source, fixed_daily_r2)
            add_scores(feature, wearable_plan, source)
        source = neural_plan.dense(delta_r2, "delta_r2")
        add_scores("delta_r2", neural_plan, source)
        if include_phase:
            phase, draws = phase_block_test(neural_plan, source, response_day)
            output.append(
                {**phase, "seed": config.seed, "permuted_variable": "delta_r2"}
            )
            phase_draws.append(draws)
        print(
            f"[permutations] {length}-day blocks; "
            f"{index} correlations" + (" + phase contrast" if include_phase else ""),
            flush=True,
        )
    return (
        pd.DataFrame(output),
        null_arrays,
        (
            pd.concat(phase_draws, ignore_index=True)
            if phase_draws
            else pd.DataFrame(
                columns=["block_days", "mean_difference", "pre_n", "response_n"]
            )
        ),
        pd.concat(diagnostics, ignore_index=True),
    )


# Finalize corrected results

CORRECTION_FIELDS = (
    "adjusted_p_value",
    "significant_adjusted_0_05",
    "correction_scope",
    "correction_method",
    "correction_n_tests",
    "correction_status",
)


def update_saved_rows(saved, corrected):
    """Transfer corrections, never replace an observed estimate or raw p."""
    keys = ["target", "variable"]
    if saved.duplicated(keys).any():
        raise ValueError("Saved results have duplicate hypotheses.")
    updates = corrected[keys + list(CORRECTION_FIELDS)]
    out = saved.drop(
        columns=[*CORRECTION_FIELDS, "significant_fdr_0_05"], errors="ignore"
    ).merge(updates, on=keys, how="left", validate="one_to_one", sort=False)
    if not out.correction_status.eq("complete").all():
        raise ValueError("A saved hypothesis is missing its corrected result.")
    return out


def apply_main_corrections(config_path="config.yaml", *, render_heatmaps=True):
    """Use fixed question scopes on all tested features, not a plotted subset.

    Both main tables must exist and use the same windows, permutation settings,
    and shared wearable/symptom observations. Read and validate everything
    before changing any result file. Missing counterpart data is an error.
    """
    config = load_config(config_path)
    base = Path(config.get("paths", {}).get("results_dir", "results")).expanduser()
    directories = {
        h: base / h / "misc/associations" / ASSOCIATION_DIRECTORY
        for h in ("right", "left")
    }
    tables, metadata, loaded = {}, {}, {}
    for h, directory in directories.items():
        names = (
            "permutation_statistics",
            "associations_full",
            "associations_primary",
            "pre_post_statistics",
            "features_full",
            "features_primary",
            "score_delta_r2_pairs",
        )
        paths = {name: directory / f"{name}.csv" for name in names}
        if missing := [str(path) for path in paths.values() if not path.exists()]:
            raise FileNotFoundError(
                "Bilateral main correction needs both processed hemispheres. "
                "Run python run.py associations --hemisphere both. Missing: "
                + ", ".join(missing)
            )
        loaded[h] = {name: pd.read_csv(path) for name, path in paths.items()}
        table = loaded[h]["permutation_statistics"]
        if not table.hemisphere.eq(h).all():
            raise ValueError("Correction inputs contain the wrong hemisphere.")
        correlations = table.loc[
            table.variable.ne("delta_r2")
            | table.target.isin(("MADRS", "YMRS", "PHQ-8", "ASRM"))
        ]
        if not correlations.test.eq(BLOCK_SPEARMAN_TEST).all():
            raise ValueError("Main correlations must use calendar-block Spearman p.")
        if (
            not table.loc[table.target.eq("Pre-DBS vs response"), "test"]
            .eq(BLOCK_MEAN_TEST)
            .all()
            or not loaded[h]["pre_post_statistics"].test.eq(BLOCK_MEAN_TEST).all()
        ):
            raise ValueError(
                "The main pre/post comparison must use calendar-block permutation. "
                "Run python run.py associations --hemisphere both."
            )
        primary = table.loc[table.is_primary_block_length.eq(True)]
        if set(primary.block_days) != {7}:
            raise ValueError("The main analysis is fixed to 7-day blocks.")
        tables[h] = table
        path = directory / "analysis_metadata.json"
        metadata[h] = json.loads(path.read_text())
        validate_analysis_scope(metadata[h], config)
        if (
            metadata[h].get("correction_policy", {}).get("id")
            not in COMPATIBLE_CORRECTION_POLICIES
        ):
            raise ValueError(
                "Saved analysis settings are outdated. Run python run.py "
                "associations --hemisphere both before correcting results."
            )
        definition = clinical_response(
            config, pd.read_csv(base / h / "misc/clinical/clinical_scores.csv")
        )
        response_day = definition["response_start_day"]
        saved_phase = metadata[h].get("pre_post_comparison", {})
        phase_tables = (
            table.loc[table.target.eq("Pre-DBS vs response")],
            loaded[h]["pre_post_statistics"],
        )
        if (
            saved_phase.get("response_start_day") != response_day
            or saved_phase.get("response_definition") != definition
            or any(
                "response_start_day" not in rows
                or not rows.response_start_day.eq(response_day).all()
                for rows in phase_tables
            )
        ):
            raise ValueError(
                "Saved response boundary is outdated; rerun associations "
                "for both hemispheres before correcting results."
            )
        for target in ("MADRS", "YMRS"):
            if metadata[h].get("assessment_windows", {}).get(target) != list(
                CLINICAL_WINDOW
            ):
                raise ValueError(
                    "Saved clinical window is outdated. Run python run.py "
                    "associations --hemisphere both before correcting results."
                )
    right, left = metadata["right"], metadata["left"]
    for name in (
        "assessment_windows",
        "minimum_valid_window_days",
        "minimum_valid_window_fraction",
    ):
        if right.get(name) != left.get(name):
            raise ValueError(f"Bilateral analysis specifications disagree: {name}.")
    for name in ("features_full", "features_primary"):
        pd.testing.assert_frame_equal(
            loaded["right"][name], loaded["left"][name], check_dtype=False
        )
    if set(tables["right"].block_days) != set(tables["left"].block_days):
        raise ValueError("Both hemispheres must have the same block sensitivities.")
    corrected, summary = correct_bilateral(
        pd.concat(tables.values(), ignore_index=True)
    )
    prepared = {}
    for h, directory in directories.items():
        all_rows = corrected.loc[corrected.hemisphere.eq(h)].copy()
        primary = all_rows.loc[all_rows.is_primary_block_length.eq(True)]
        prepared[h] = {
            name: update_saved_rows(loaded[h][name], primary)
            for name in (
                "associations_full",
                "associations_primary",
                "pre_post_statistics",
            )
        }
        prepared[h]["permutation_statistics"] = all_rows
        prepared[h]["permutation_sensitivity_summary"] = sensitivity_summary(
            all_rows
        ).assign(hemisphere=h)
    primary_all = corrected.loc[corrected.is_primary_block_length.eq(True)]
    primary_madrs = primary_all.loc[
        primary_all.target.eq("MADRS") & primary_all.variable.eq("delta_r2")
    ]
    main_summary = summary.loc[summary.block_days.eq(7)].copy()
    for h, directory in directories.items():
        for name, table in prepared[h].items():
            table.to_csv(directory / f"{name}.csv", index=False)
        main_summary.to_csv(directory / "correction_summary.csv", index=False)
        primary_madrs.to_csv(directory / "primary_madrs_neural.csv", index=False)
        meta = metadata[h]
        meta["fdr_scope"] = "split_wearable_symptom_and_per_hemisphere_neural"
        meta["correction_status"] = "complete"
        meta["correction_policy"] = {
            "id": POLICY_ID,
            "primary_relationship": "MADRS–ΔR²",
            "primary_hemispheres": ["right", "left"],
            "primary_designation": (
                "investigator confirmed prior hypothesis designation"
            ),
            "primary_window": list(CLINICAL_WINDOW),
            "clinical_window_selected_after_sensitivity_analysis": True,
            "primary_block_days": 7,
            "groups": main_summary.drop(columns="block_days").to_dict("records"),
            "includes_all_tested_wearable_features": True,
            "shared_wearable_symptom_tests_count_once": True,
            "symptom_neural_tests_per_hemisphere": len(SCORE_TARGETS),
            "symptom_neural_adjustment": "fdr_bh",
            "symptom_neural_scales_adjusted_together": True,
            "symptom_neural_adjusted_across_hemispheres": False,
            "wearable_clinical_and_self_report_adjusted_together": False,
            "wearable_neural_adjusted_across_hemispheres": False,
            "phase_tests_per_hemisphere": 1,
            "phase_adjustment": "none",
            "phase_in_symptom_neural_fdr": False,
            "phase_p_values_reported_unadjusted": True,
            "phase_adjusted_across_hemispheres": False,
            "controls_fdr_within_each_scope_not_globally": True,
            "correction_policy_changed_after_inspecting_results": True,
            "hypothesis_designation_does_not_establish_test_prespecification": True,
            "not_correction_across_previous_model_window_search": True,
        }
        meta["permutation_testing"]["sensitivity_p_values"] = (
            "same correction scopes at each sensitivity length; no best length selected"
        )
        (directory / "analysis_metadata.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        if render_heatmaps:
            statistics = prepared[h]["associations_full"]
            plot_full_association_heatmap(
                statistics=statistics.loc[statistics.variable.ne("delta_r2")],
                manifest=loaded[h]["features_full"],
                score_r2_statistics=statistics.loc[statistics.variable.eq("delta_r2")],
                score_r2_pairs=loaded[h]["score_delta_r2_pairs"],
                output_path=directory / "associations_full.svg",
            )
        print(
            f"[corrected] {h}: four symptom–neural tests adjusted together; "
            "standalone phase p unadjusted; "
            "separate clinician-rated and self-report wearable groups; "
            "within-hemisphere wearable-neural FDR",
            flush=True,
        )
    return corrected, main_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrections-only", action="store_true")
    if parser.parse_args().corrections_only:
        apply_main_corrections()
    else:
        run_associations()
