from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

RESULTS_DIR = Path(__file__).resolve().parent / "analysis_results"
FEATURES = [
    "aperiodic_offset",
    "aperiodic_exponent",
    "delta_band_power_sum",
    "theta_band_power_sum",
    "alpha_band_power_sum",
    "low_beta_band_power_sum",
    "high_beta_band_power_sum",
    "low_gamma_band_power_sum",
    "high_gamma_band_power_sum",
]


RANDOM_STATE = 42
ALPHA = 0.05


def mean_diff(x, y, axis=-1):
    return np.mean(x, axis=axis) - np.mean(y, axis=axis)


def permutation_p(reference: np.ndarray, data: np.ndarray, n_resamples: int) -> tuple[float, float]:
    if len(reference) < 2 or len(data) < 2:
        return np.nan, np.nan
    res = stats.permutation_test(
        (reference, data),
        mean_diff,
        vectorized=True,
        n_resamples=n_resamples,
        alternative="two-sided",
        random_state=RANDOM_STATE,
    )
    return float(res.statistic), float(res.pvalue)


def visit_stats(df: pd.DataFrame, hemisphere: str, n_resamples: int) -> pd.DataFrame:
    """Mean/std per visit-date and permutation test of each against the first visit-date."""
    rows = []
    for feature in FEATURES:
        reference = None
        for (visit, date), frame in df.groupby(["visit", "date"], sort=True):
            data = pd.to_numeric(frame[feature], errors="coerce").dropna().to_numpy(dtype=float)
            if reference is None:
                reference = (visit, date, data)
            is_ref = data is reference[2]
            diff, p = (np.nan, np.nan) if is_ref else permutation_p(reference[2], data, n_resamples)
            rows.append(
                {
                    "hemisphere": hemisphere,
                    "feature": feature,
                    "visit": visit,
                    "date": date,
                    "n": len(data),
                    "mean": np.mean(data) if len(data) else np.nan,
                    "std": np.std(data) if len(data) else np.nan,
                    "reference_visit": reference[0],
                    "reference_date": reference[1],
                    "mean_diff_ref_minus_visit": diff,
                    "p_value": p,
                }
            )
    return pd.DataFrame(rows)


def adjust(frame: pd.DataFrame, method: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["p_adj"] = np.nan
    mask = frame["p_value"].notna()
    if mask.any():
        frame.loc[mask, "p_adj"] = multipletests(frame.loc[mask, "p_value"], method=method)[1]
    frame["significant"] = (frame["p_adj"] < ALPHA).astype(object)
    frame.loc[~mask, "significant"] = pd.NA
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=RESULTS_DIR / "daytime_specparam_10s_features.csv")
    parser.add_argument("--output", default=RESULTS_DIR / "daytime_specparam_10s_visit_stats.csv")
    parser.add_argument("--n-resamples", type=int, default=10000)
    parser.add_argument("--window", default="5min", help="Median-aggregation window.")
    parser.add_argument("--bonferroni", action="store_true", help="Use Bonferroni instead of BH.")
    args = parser.parse_args()
    method = "bonferroni" if args.bonferroni else "fdr_bh"

    raw = pd.read_csv(args.input)
    raw["window"] = pd.to_datetime(raw["datetime"], utc=True).dt.floor(args.window)
    keys = ["hemisphere", "visit", "date", "responder", "window"]
    full = raw.groupby(keys, as_index=False, sort=False)[FEATURES].median()
    print(f"Median per {args.window} window: {len(raw)} -> {len(full)} samples; correction: {method}")

    # Same families as plot_analysis.py: left+right form one family, pooled forms its own
    per_hemi = pd.concat(
        [visit_stats(full[full["hemisphere"] == h], h, args.n_resamples) for h in ("left", "right")],
        ignore_index=True,
    )
    pooled = visit_stats(full, "all", args.n_resamples)
    out = pd.concat([adjust(per_hemi, method), adjust(pooled, method)], ignore_index=True)

    out.to_csv(args.output, index=False)
    with pd.option_context("display.max_rows", None, "display.width", 250):
        print(out.round(4).to_string(index=False))
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
