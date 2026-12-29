"""Build the native-resolution Oura MET timeseries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from figure2.data_processing.common import (
    load_config,
    load_study_dates,
    local_timezone,
    misc_dir,
    restrict_analysis_dates,
)
from figure2.data_processing.oura.pull_raw_data import (
    pull_raw_oura_data,
)


def _remove_flatline_runs(
    met: pd.Series,
    *,
    min_met_keep: float = 0.9,
    flatline_value: float = 0.9,
    flatline_hours_threshold: float = 6.0,
    bin_minutes: int = 1,
) -> pd.Series:
    """Remove long MET=0.9 flatlines using the accepted Figure 2 rule."""
    values = pd.to_numeric(met, errors="coerce")
    values = values.where(values >= min_met_keep)

    is_flat = values.notna() & np.isclose(
        values.to_numpy(dtype=float),
        flatline_value,
        atol=1e-9,
    )

    threshold = int(flatline_hours_threshold * 60 / bin_minutes)

    mask = pd.Series(is_flat, index=values.index)
    groups = mask.ne(mask.shift()).cumsum()
    run_lengths = mask.groupby(groups).transform("sum")

    return values.mask(mask & (run_lengths >= threshold))


def build_met_matrix(
    met_timeseries: pd.DataFrame,
    dbs_on_date: str | pd.Timestamp,
    *,
    bin_minutes: int = 1,
    min_met_keep: float = 0.9,
    flatline_value: float = 0.9,
    flatline_hours_threshold: float = 6.0,
) -> pd.DataFrame:
    """
    Build the accepted Figure 2 Panel B matrix.

    Rows are local time-of-day bins and columns are days from DBS activation.
    """
    required = {"timestamp_local", "met"}
    missing = required - set(met_timeseries.columns)

    if missing:
        raise ValueError(f"MET timeseries missing columns: {sorted(missing)}")

    df = met_timeseries[["timestamp_local", "met"]].copy()

    df["timestamp_local"] = pd.to_datetime(
        df["timestamp_local"],
        errors="coerce",
    )
    df["met"] = pd.to_numeric(
        df["met"],
        errors="coerce",
    )

    df = df.dropna(subset=["timestamp_local", "met"])
    df = df[df["met"] >= min_met_keep].copy()

    dbs_on_date = pd.Timestamp(dbs_on_date).normalize()

    df["date"] = df["timestamp_local"].dt.normalize()
    df["day"] = (df["date"] - dbs_on_date).dt.days.astype(int)

    minutes = df["timestamp_local"].dt.hour * 60 + df["timestamp_local"].dt.minute
    df["tod_bin"] = (minutes // bin_minutes).astype(int)

    bins_per_day = int(24 * 60 / bin_minutes)

    df = df[
        df["tod_bin"].between(
            0,
            bins_per_day - 1,
        )
    ].copy()

    df = df.sort_values("timestamp_local").drop_duplicates(
        ["tod_bin", "day"],
        keep="last",
    )

    matrix = (
        df.pivot(
            index="tod_bin",
            columns="day",
            values="met",
        )
        .reindex(index=range(bins_per_day))
        .sort_index(axis=1)
    )

    if matrix.empty:
        return matrix

    matrix = matrix.reindex(
        columns=range(
            int(matrix.columns.min()),
            int(matrix.columns.max()) + 1,
        )
    )

    matrix = matrix.apply(
        lambda column: _remove_flatline_runs(
            column,
            min_met_keep=min_met_keep,
            flatline_value=flatline_value,
            flatline_hours_threshold=flatline_hours_threshold,
            bin_minutes=bin_minutes,
        ),
        axis=0,
    )

    return matrix


def expand_met_record(
    record: dict[str, Any],
    *,
    patient_id: str,
    source_file: Path,
) -> list[dict[str, Any]]:
    """Expand one Oura daily_activity MET array."""
    met = record.get("met")

    if not isinstance(met, dict):
        return []

    items = met.get("items")

    if not isinstance(items, list):
        return []

    start_time = met.get("timestamp") or record.get("timestamp")
    start = pd.to_datetime(
        start_time,
        errors="coerce",
        utc=True,
    )

    if pd.isna(start):
        return []

    interval_seconds = float(met.get("interval") or 60)
    interval = pd.to_timedelta(interval_seconds, unit="s")

    record_id = record.get("id") or record.get("document_id")
    day = record.get("day") or record.get("date")

    rows: list[dict[str, Any]] = []

    for offset, value in enumerate(items):
        rows.append(
            {
                "patient_id": patient_id,
                "timestamp_utc": start + offset * interval,
                "met": pd.to_numeric(value, errors="coerce"),
                "source_day": day,
                "record_id": record_id,
                "source_file": str(source_file),
                "interval_seconds": interval_seconds,
            }
        )

    return rows


def build_oura_met_timeseries(
    config_path: str | Path = "config.yaml",
    *,
    save: bool = True,
) -> pd.DataFrame:
    """Build the cleaned Oura MET timeseries for the configured patient."""
    config = load_config(config_path)

    patient_id = str(config["patient_id"])
    raw = pull_raw_oura_data(config_path)
    home_timezone = local_timezone(config)
    activity_records = raw.get("daily_activity", [])

    rows: list[dict[str, Any]] = []

    for source_file, record in activity_records:
        rows.extend(
            expand_met_record(
                record,
                patient_id=patient_id,
                source_file=source_file,
            )
        )

    if not rows:
        raise ValueError(f"No MET timeseries data found for {patient_id}.")

    met = pd.DataFrame(rows)

    met["timestamp_utc"] = pd.to_datetime(
        met["timestamp_utc"],
        errors="coerce",
        utc=True,
    )
    met["met"] = pd.to_numeric(
        met["met"],
        errors="coerce",
    )

    met = met.dropna(subset=["timestamp_utc", "met"]).copy()

    # Match the Figure 2 preprocessing rule.
    met.loc[met["met"] < 0.9, "met"] = np.nan

    met["timestamp_local"] = (
        met["timestamp_utc"].dt.tz_convert(home_timezone).dt.tz_localize(None)
    )
    met["date"] = met["timestamp_local"].dt.normalize()
    met = restrict_analysis_dates(met, "date", config)

    met = (
        met.sort_values(["timestamp_utc", "source_file"])
        .drop_duplicates(
            subset=["timestamp_utc"],
            keep="last",
        )
        .reset_index(drop=True)
    )

    columns = [
        "patient_id",
        "timestamp_utc",
        "timestamp_local",
        "date",
        "met",
        "source_day",
        "record_id",
        "source_file",
        "interval_seconds",
    ]
    met = met[columns]

    _, dbs_on_date = load_study_dates(config, patient_id)

    met_matrix = build_met_matrix(
        met,
        dbs_on_date=dbs_on_date,
    )

    if save:
        output_dir = misc_dir(config) / "misc" / "oura"
        output_dir.mkdir(parents=True, exist_ok=True)
        matrix_path = output_dir / "met_matrix.parquet"
        met_matrix.to_parquet(matrix_path)
        metadata_path = output_dir / "metadata.json"
        metadata_path.write_text(
            json.dumps({"timezone": str(home_timezone)}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[Oura] Saved MET matrix: {matrix_path}")
        print(f"[Oura] Saved metadata: {metadata_path}")

    print(f"[Oura] MET rows: {len(met)}")
    print(
        f"[Oura] MET range: "
        f"{met['timestamp_local'].min()} to "
        f"{met['timestamp_local'].max()}"
    )

    return met


if __name__ == "__main__":
    build_oura_met_timeseries()
