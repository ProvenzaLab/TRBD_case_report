"""Build a one-row-per-day Oura feature table."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from figure2.data_processing.common import (
    load_config,
    misc_dir,
    restrict_analysis_dates,
)
from figure2.data_processing.oura.pull_raw_data import (
    DAILY_ENDPOINTS,
    pull_raw_oura_data,
)


def flatten_dict(
    data: dict[str, Any],
    prefix: str = "",
) -> dict[str, Any]:
    """
    Flatten nested dictionaries.

    Lists are excluded because they usually represent native-resolution
    timeseries such as MET.
    """
    flattened: dict[str, Any] = {}

    for key, value in data.items():
        name = f"{prefix}_{key}" if prefix else str(key)

        if isinstance(value, dict):
            flattened.update(flatten_dict(value, name))
        elif isinstance(value, list):
            continue
        else:
            flattened[name] = value

    return flattened


def extract_daily_record(
    record: dict[str, Any],
    *,
    endpoint: str,
    patient_id: str,
    source_file: Path,
) -> dict[str, Any]:
    """Convert one raw Oura record to a flat daily row."""
    row: dict[str, Any] = {
        "patient_id": patient_id,
        "endpoint": endpoint,
        "record_id": (record.get("id") or record.get("document_id")),
        "source_file": str(source_file),
    }

    row.update(flatten_dict(record))
    return row


def resolve_date(df: pd.DataFrame) -> pd.Series:
    """Resolve the most appropriate daily date column."""
    for column in ["day", "date"]:
        if column in df.columns:
            return pd.to_datetime(
                df[column],
                errors="coerce",
            ).dt.normalize()

    return pd.Series(pd.NaT, index=df.index)


def first_non_null(series: pd.Series) -> Any:
    """Return the first nonmissing value in a group."""
    values = series.dropna()
    return values.iloc[0] if not values.empty else pd.NA


def endpoint_to_daily_wide(
    endpoint_df: pd.DataFrame,
    endpoint: str,
) -> pd.DataFrame:
    """Convert one endpoint into one row per patient and date."""
    df = endpoint_df.copy()
    df["date"] = resolve_date(df)

    df = df.dropna(subset=["patient_id", "date"]).copy()

    if endpoint == "sleep":
        # Use one complete main sleep record rather than mixing first-nonnull
        # fields from overnight sleep, naps, and duplicate exports.
        if "type" in df:
            df = df[df["type"].eq("long_sleep")].copy()
        if "total_sleep_duration" in df:
            df["_duration"] = pd.to_numeric(df["total_sleep_duration"], errors="coerce")
            df = df.sort_values(
                ["_duration", "source_file"], ascending=False, na_position="last"
            ).drop_duplicates(["patient_id", "date"], keep="first")
            df = df.drop(columns="_duration")
        else:
            df = df.sort_values("source_file").drop_duplicates(
                ["patient_id", "date"], keep="last"
            )

    identifier_columns = {
        "patient_id",
        "endpoint",
        "record_id",
        "source_file",
        "day",
        "date",
        "id",
        "document_id",
    }

    value_columns = [
        column
        for column in df.columns
        if column not in identifier_columns and not df[column].isna().all()
    ]

    output = df[["patient_id", "date", *value_columns]].copy()

    output = output.rename(
        columns={
            column: (
                column if column.startswith(f"{endpoint}_") else f"{endpoint}_{column}"
            )
            for column in value_columns
        }
    )

    value_columns = [
        column for column in output.columns if column not in {"patient_id", "date"}
    ]

    return output.groupby(
        ["patient_id", "date"],
        as_index=False,
    )[value_columns].agg(first_non_null)


def build_oura_daily_features(
    config_path: str | Path = "config.yaml",
    *,
    save: bool = True,
) -> pd.DataFrame:
    """
    Build a compact one-row-per-day Oura feature table.

    This retains native Oura daily fields but does not yet add rolling,
    normalized, or circadian features.
    """
    config = load_config(config_path)
    patient_id = str(config["patient_id"])

    raw = pull_raw_oura_data(config_path)

    endpoint_tables: list[pd.DataFrame] = []

    for endpoint in sorted(DAILY_ENDPOINTS):
        records = raw.get(endpoint, [])

        rows = [
            extract_daily_record(
                record,
                endpoint=endpoint,
                patient_id=patient_id,
                source_file=source_file,
            )
            for source_file, record in records
        ]

        if not rows:
            continue

        endpoint_raw = pd.DataFrame(rows)
        endpoint_daily = endpoint_to_daily_wide(
            endpoint_raw,
            endpoint,
        )

        if not endpoint_daily.empty:
            endpoint_tables.append(endpoint_daily)

    if not endpoint_tables:
        raise ValueError(f"No daily Oura records found for {patient_id}.")

    daily = endpoint_tables[0]

    for table in endpoint_tables[1:]:
        daily = daily.merge(
            table,
            on=["patient_id", "date"],
            how="outer",
        )

    daily = daily.sort_values(["patient_id", "date"]).reset_index(drop=True)
    daily = restrict_analysis_dates(daily, "date", config)

    if save:
        output_dir = misc_dir(config) / "misc" / "oura"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / "daily_features.parquet"
        daily.to_parquet(output_path, index=False)

        print(f"[Oura] Saved daily features: {output_path}")

    print(f"[Oura] Daily rows: {len(daily)}")
    print(f"[Oura] Daily range: {daily['date'].min()} to {daily['date'].max()}")

    return daily


if __name__ == "__main__":
    build_oura_daily_features()
