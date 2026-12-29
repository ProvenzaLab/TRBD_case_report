"""Build the selected hemisphere's cleaned LFP timeseries for Figure 2."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from figure2.data_processing.common import (
    analysis_scope_metadata,
    load_config,
    local_timezone,
    misc_dir,
    restrict_analysis_dates,
    selected_hemisphere,
)


def report_datetime(source_file: str) -> pd.Timestamp:
    """Extract the Percept report datetime from its filename."""
    matches = re.findall(r"(\d{8}T\d{6})", str(source_file))

    if not matches:
        return pd.NaT

    return pd.to_datetime(
        matches[-1],
        format="%Y%m%dT%H%M%S",
        errors="coerce",
        utc=True,
    )


def remove_superseded_overlaps(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep newer Percept exports when files contain overlapping historical data.
    """
    out = df.copy()
    out["report_datetime"] = out["source_file"].map(report_datetime)

    file_ranges = (
        out.groupby("source_file")
        .agg(
            first_timestamp=("timestamp", "min"),
            last_timestamp=("timestamp", "max"),
            report_datetime=("report_datetime", "first"),
        )
        .reset_index()
        .sort_values(["report_datetime", "source_file"])
        .reset_index(drop=True)
    )

    remove_indices: set[int] = set()

    for index, older in file_ranges.iterrows():
        newer_files = file_ranges.iloc[index + 1 :]

        for _, newer in newer_files.iterrows():
            overlap = out["source_file"].eq(older["source_file"]) & out[
                "timestamp"
            ].between(
                newer["first_timestamp"] - pd.Timedelta("20min"),
                newer["last_timestamp"] + pd.Timedelta("20min"),
            )

            remove_indices.update(out.index[overlap].tolist())

    return (
        out.drop(index=list(remove_indices))
        .drop(columns="report_datetime")
        .reset_index(drop=True)
    )


def remove_duplicate_samples(
    df: pd.DataFrame, hemisphere: str = "right"
) -> pd.DataFrame:
    """Remove exact and nearby repeated samples."""
    power, stimulation = f"lfp_{hemisphere}", f"stim_{hemisphere}"
    out = (
        df.sort_values(["timestamp", "source_file"])
        .drop_duplicates(
            subset=["timestamp", power, stimulation],
            keep="last",
        )
        .reset_index(drop=True)
    )

    previous_timestamp = out["timestamp"].shift()
    previous_lfp = out[power].shift()
    previous_stim = out[stimulation].shift()

    nearby_repeat = (
        (out["timestamp"] - previous_timestamp).abs().lt(pd.Timedelta("9min"))
        & out[power].eq(previous_lfp)
        & (
            out[stimulation].eq(previous_stim)
            | (out[stimulation].isna() & previous_stim.isna())
        )
    )

    return out.loc[~nearby_repeat].reset_index(drop=True)


def correct_overvoltage(df: pd.DataFrame, hemisphere: str = "right") -> pd.DataFrame:
    """Apply Hanish et al.'s OvER correction, without magnitude/z-score masking.

    Each stored average contains 60 measurements. The device substitutes
    UINT32_MAX for overvoltage events; remove those contributions and average
    the remaining measurements (published equations 5–6 and author code).
    """
    out = df.copy()
    power = f"lfp_{hemisphere}"
    x = pd.to_numeric(out[power], errors="coerce")
    valid = np.isfinite(x) & x.ge(0) & x.le(2**32 - 1)
    counts = np.floor(x.where(valid) / ((2**32 - 1) / 60))
    recoverable = valid & counts.lt(60)
    corrected = pd.Series(np.nan, index=out.index, dtype=float)
    corrected.loc[recoverable] = (
        60 * x.loc[recoverable] - counts.loc[recoverable] * (2**32 - 1)
    ) / (60 - counts.loc[recoverable])
    out[f"{power}_num_overages"] = counts.astype("Int64")
    out[f"{power}_corrected"] = corrected
    out[f"{power}_processed"] = corrected
    return out


def interpolate_short_gaps(values: pd.Series, max_gap: int = 12) -> pd.Series:
    """PCHIP-fill complete interior gaps only; never extrapolate or fill edges."""
    out = pd.to_numeric(values, errors="coerce").copy()
    valid = np.flatnonzero(np.isfinite(out.to_numpy(float)))
    missing = np.flatnonzero(~np.isfinite(out.to_numpy(float)))
    if len(valid) < 2 or not len(missing):
        return out
    interpolator = PchipInterpolator(valid, out.iloc[valid], extrapolate=False)
    for gap in np.split(missing, np.flatnonzero(np.diff(missing) != 1) + 1):
        if len(gap) <= max_gap and gap[0] > valid[0] and gap[-1] < valid[-1]:
            out.iloc[gap] = interpolator(gap)
    return out


def regularize_timeseries(df: pd.DataFrame, hemisphere: str) -> pd.DataFrame:
    """Assign unique UTC 10-minute bins before bounded interpolation."""
    power = f"lfp_{hemisphere}"
    out = df.copy()
    out["time_bin"] = out["timestamp"].dt.ceil("10min")
    out = out.sort_values(["timestamp", "source_file"]).drop_duplicates(
        "time_bin", keep="last"
    )
    out = out.set_index("time_bin").sort_index()
    grid = pd.date_range(out.index.min(), out.index.max(), freq="10min")
    out = out.reindex(grid.rename("time_bin"))
    out[f"{power}_processed"] = interpolate_short_gaps(out[f"{power}_corrected"])
    out[f"{power}_interpolated"] = (
        out[f"{power}_corrected"].isna() & out[f"{power}_processed"].notna()
    )
    out["patient_id"] = str(df["patient_id"].iloc[0])
    out["hemisphere"] = hemisphere
    return out.reset_index()


def add_daily_zscore(df: pd.DataFrame, hemisphere: str = "right") -> pd.DataFrame:
    """Z-score processed LFP within each local calendar day."""
    out = df.copy()

    power = f"lfp_{hemisphere}"
    grouped = out.groupby("date")[f"{power}_processed"]

    mean = grouped.transform("mean")
    std = grouped.transform("std")

    out[f"{power}_z"] = (out[f"{power}_processed"] - mean) / std

    out.loc[
        std.isna() | std.eq(0),
        f"{power}_z",
    ] = np.nan

    return out


def build_timeseries_df(
    config_path: str | Path = "config.yaml",
) -> pd.DataFrame:
    """Build the selected hemisphere's timeseries from its saved raw data."""
    config = load_config(config_path)
    hemisphere = selected_hemisphere(config)
    power = f"lfp_{hemisphere}"

    home_timezone = local_timezone(config)
    output_dir = misc_dir(config) / "misc" / "neural"
    input_path = output_dir / "raw_lfp.parquet"

    if not input_path.exists():
        raise FileNotFoundError(
            f"Raw LFP file not found: {input_path}\n"
            "Run:\n"
            "python -m figure2.data_processing.neural.pull_raw_data"
        )

    df = pd.read_parquet(input_path)
    if not df["patient_id"].astype(str).eq(str(config["patient_id"])).all():
        raise ValueError("Raw LFP patient does not match the configured patient.")
    if power not in df or f"stim_{hemisphere}" not in df:
        raise ValueError(
            f"Raw LFP table does not contain {hemisphere}-hemisphere data."
        )
    if "hemisphere" in df and not df["hemisphere"].eq(hemisphere).all():
        raise ValueError(f"Raw LFP hemisphere does not match {hemisphere}.")
    df["hemisphere"] = hemisphere

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True,
    )
    df = df.dropna(subset=["timestamp"])
    # Exclude out-of-scope bins before interpolation, so a recording after the
    # endpoint cannot fill a preceding gap or affect within-day normalization.
    df["time_bin"] = df["timestamp"].dt.ceil("10min")
    df = restrict_analysis_dates(df, "time_bin", config, utc=True)
    if df.empty:
        raise ValueError("Raw LFP table contains no valid timestamps.")

    df = remove_superseded_overlaps(df)
    df = remove_duplicate_samples(df, hemisphere)
    df = correct_overvoltage(df, hemisphere)
    df = regularize_timeseries(df, hemisphere)

    df["timestamp_local"] = (
        df["time_bin"].dt.tz_convert(home_timezone).dt.tz_localize(None)
    )
    df["date"] = df["timestamp_local"].dt.normalize()

    df["time_of_day"] = df["timestamp_local"].dt.time

    df = add_daily_zscore(df, hemisphere)

    df = (
        df[
            [
                "patient_id",
                "hemisphere",
                "timestamp",
                "timestamp_local",
                "time_bin",
                "date",
                "time_of_day",
                power,
                f"{power}_corrected",
                f"{power}_processed",
                f"{power}_z",
                f"{power}_num_overages",
                f"{power}_interpolated",
                f"stim_{hemisphere}",
                "source_file",
            ]
        ]
        .sort_values("time_bin")
        .reset_index(drop=True)
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "lfp_timeseries.parquet"
    df.to_parquet(output_path, index=False)
    metadata_path = output_dir / "processing_metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "patient_id": str(config["patient_id"]),
                "hemisphere": hemisphere,
                "timezone": str(home_timezone),
                "analysis_scope": analysis_scope_metadata(config),
                "artifact_correction": "OvER (floor estimator; Hanish et al., 2025)",
                "magnitude_or_zscore_filter": False,
                "maximum_pchip_gap_samples": 12,
                "n_observed_bins": int(df[power].notna().sum()),
                "n_overvoltage_bins": int(df[f"{power}_num_overages"].gt(0).sum()),
                "n_interpolated_bins": int(df[f"{power}_interpolated"].sum()),
                "n_missing_bins": int(df[f"{power}_processed"].isna().sum()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"[saved] {output_path}")
    print(f"[rows] {len(df)}")

    return df


if __name__ == "__main__":
    build_timeseries_df()
