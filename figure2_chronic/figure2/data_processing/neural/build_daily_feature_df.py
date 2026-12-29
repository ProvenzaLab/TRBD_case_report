"""Compute hemisphere-specific daily LFP AR(1) predictability features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from figure2.data_processing.common import (
    load_config,
    load_study_dates,
    misc_dir,
    restrict_analysis_dates,
    selected_hemisphere,
)

SAMPLES_PER_DAY = 24 * 6
MIN_TRAIN_SAMPLES = SAMPLES_PER_DAY
MIN_TEST_SAMPLES = SAMPLES_PER_DAY // 2


def safe_r2(
    observed: np.ndarray,
    predicted: np.ndarray,
) -> float:
    """Calculate held-out R²; negative values are valid and are retained."""
    valid = np.isfinite(observed) & np.isfinite(predicted)

    observed = observed[valid]
    predicted = predicted[valid]

    if len(observed) < MIN_TEST_SAMPLES:
        return np.nan

    ss_res = np.sum((observed - predicted) ** 2)
    ss_tot = np.sum((observed - observed.mean()) ** 2)

    if ss_tot == 0:
        return np.nan

    r2 = 1 - ss_res / ss_tot

    if not np.isfinite(r2):
        return np.nan

    return float(r2)


def add_contiguous_lag(df: pd.DataFrame, hemisphere: str = "right") -> pd.DataFrame:
    """Add lag-1 values without carrying across missing 10-minute intervals."""
    out = df.sort_values("time_bin").copy()

    value_column = f"lfp_{hemisphere}_z"
    valid = out[value_column].notna()
    contiguous = out["time_bin"].diff().eq(pd.Timedelta("10min"))

    new_segment = ~contiguous | ~valid | ~valid.shift(fill_value=False)

    out["_segment"] = new_segment.cumsum()
    out[f"{value_column}_lag1"] = out.groupby("_segment")[value_column].shift(1)

    return out


def fit_test_day(
    df: pd.DataFrame,
    test_date: pd.Timestamp,
    hemisphere: str = "right",
) -> dict | None:
    """Train on the previous two calendar days and evaluate the current day."""
    power = f"lfp_{hemisphere}"
    value_column, lag_column = f"{power}_z", f"{power}_z_lag1"
    training_dates = [
        test_date - pd.Timedelta(days=2),
        test_date - pd.Timedelta(days=1),
    ]

    train = df[df["date"].isin(training_dates)].dropna(
        subset=[value_column, lag_column]
    )

    # Follow the paper's Methods: both preceding calendar days contribute,
    # with 144 valid lag–target pairs for training and 72 for testing.
    if train["date"].nunique() != 2:
        return None

    test = df[df["date"].eq(test_date)].dropna(subset=[value_column, lag_column])

    if len(train) < MIN_TRAIN_SAMPLES:
        return None

    if len(test) < MIN_TEST_SAMPLES:
        return None

    x_train = train[lag_column].to_numpy(dtype=float)
    y_train = train[value_column].to_numpy(dtype=float)

    denominator = np.dot(x_train, x_train)

    if denominator == 0:
        return None

    phi_1 = np.dot(x_train, y_train) / denominator

    x_test = test[lag_column].to_numpy(dtype=float)
    y_test = test[value_column].to_numpy(dtype=float)

    prediction = phi_1 * x_test

    return {
        "date": test_date,
        f"{power}_phi_1": float(phi_1),
        f"{power}_dayR2": safe_r2(y_test, prediction),
        "n_train": len(train),
        "n_test": len(test),
    }


def load_dbs_on_date(
    config: dict,
    patient_id: str,
) -> pd.Timestamp:
    """Load the exact DBS Activation visit date."""
    return load_study_dates(config, patient_id)[1]


def add_pre_dbs_delta_r2(
    daily: pd.DataFrame,
    dbs_on_date: pd.Timestamp,
    hemisphere: str = "right",
) -> pd.DataFrame:
    """
    Subtract this hemisphere's own mean valid daily R² strictly before DBS.
    The opposite hemisphere is never used to fill a missing baseline.
    """
    out = daily.copy()
    power = f"lfp_{hemisphere}"
    r2_column = f"{power}_dayR2"

    out["date"] = pd.to_datetime(
        out["date"],
        errors="coerce",
    ).dt.normalize()

    out[r2_column] = pd.to_numeric(
        out[r2_column],
        errors="coerce",
    )

    out["days_since_dbs_on"] = (
        out["date"] - pd.Timestamp(dbs_on_date).normalize()
    ).dt.days

    pre_dbs_values = out.loc[
        out["days_since_dbs_on"].lt(0),
        r2_column,
    ].dropna()

    if pre_dbs_values.empty:
        raise ValueError(
            "No valid pre-DBS daily R² values were available. "
            f"Cannot calculate delta_{power}_dayR2."
        )

    baseline = float(pre_dbs_values.mean())

    out[f"{power}_pre_dbs_mean_dayR2"] = baseline
    out[f"delta_{power}_dayR2"] = out[r2_column] - baseline

    return out


def build_daily_feature_df(
    config_path: str | Path = "config.yaml",
) -> pd.DataFrame:
    """Build daily neural predictability from the saved LFP timeseries."""
    config = load_config(config_path)
    hemisphere = selected_hemisphere(config)
    power = f"lfp_{hemisphere}"
    r2_column, delta_column = f"{power}_dayR2", f"delta_{power}_dayR2"
    baseline_column = f"{power}_pre_dbs_mean_dayR2"

    patient_id = str(config["patient_id"])
    results_dir = misc_dir(config)

    neural_dir = results_dir / "misc" / "neural"
    input_path = neural_dir / "lfp_timeseries.parquet"
    output_path = neural_dir / "daily_predictability.csv"

    if not input_path.exists():
        raise FileNotFoundError(
            f"Processed LFP timeseries not found: {input_path}\n"
            "Run:\n"
            "python -m figure2.data_processing.neural.build_timeseries_df"
        )

    timeseries = pd.read_parquet(input_path)
    if "hemisphere" in timeseries and not timeseries["hemisphere"].eq(hemisphere).all():
        raise ValueError(f"Processed LFP hemisphere does not match {hemisphere}.")

    if "patient_id" in timeseries.columns:
        timeseries = timeseries[
            timeseries["patient_id"].astype(str).eq(patient_id)
        ].copy()

    required = {
        "time_bin",
        "date",
        f"{power}_z",
    }
    missing = required - set(timeseries.columns)

    if missing:
        raise ValueError(
            f"Processed LFP timeseries is missing required columns: {sorted(missing)}"
        )

    timeseries["time_bin"] = pd.to_datetime(
        timeseries["time_bin"],
        errors="coerce",
        utc=True,
    )
    timeseries["date"] = pd.to_datetime(
        timeseries["date"],
        errors="coerce",
    ).dt.normalize()
    timeseries[f"{power}_z"] = pd.to_numeric(
        timeseries[f"{power}_z"],
        errors="coerce",
    )

    timeseries = timeseries.dropna(subset=["time_bin", "date"]).copy()
    timeseries = restrict_analysis_dates(timeseries, "date", config)

    timeseries = add_contiguous_lag(timeseries, hemisphere)

    rows: list[dict] = []

    for date in sorted(timeseries["date"].dropna().unique()):
        result = fit_test_day(
            timeseries,
            pd.Timestamp(date),
            hemisphere,
        )

        if result is not None:
            result["patient_id"] = patient_id
            result["hemisphere"] = hemisphere
            rows.append(result)

    daily = pd.DataFrame(rows)

    if daily.empty:
        raise ValueError("No valid daily AR(1) R² values were generated.")

    dbs_on_date = load_dbs_on_date(
        config=config,
        patient_id=patient_id,
    )

    daily = add_pre_dbs_delta_r2(
        daily=daily,
        dbs_on_date=dbs_on_date,
        hemisphere=hemisphere,
    )

    daily = (
        daily[
            [
                "patient_id",
                "hemisphere",
                "date",
                "days_since_dbs_on",
                r2_column,
                baseline_column,
                delta_column,
                f"{power}_phi_1",
                "n_train",
                "n_test",
            ]
        ]
        .sort_values("date")
        .reset_index(drop=True)
    )

    neural_dir.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output_path, index=False)

    baseline = daily[baseline_column].iloc[0]

    print(f"[saved] {output_path}")
    print(f"[DBS on] {dbs_on_date.date()}")
    print(f"[hemisphere] {hemisphere}")
    print(f"[valid raw R² days] {daily[r2_column].notna().sum()}")
    print(
        "[valid pre-DBS R² days] "
        f"{daily.loc[daily['days_since_dbs_on'] < 0, r2_column].notna().sum()}"
    )
    print(f"[pre-DBS mean R²] {baseline:.6f}")
    print(f"[valid delta-R² days] {daily[delta_column].notna().sum()}")

    return daily


if __name__ == "__main__":
    build_daily_feature_df()
