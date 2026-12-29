"""Build the canonical daily behavioral table for Figure 2 associations.

Inputs
------
results/oura/daily_features.parquet
results/oura/met_matrix.parquet
config.yaml

Output
-------
results/associations/daily_behavior.csv

The output contains:
    patient_id
    Date
    day
    days_since_dbs_on
    numeric daily Oura features
    circadian_RA
    circadian_IS
    circadian_IV
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from figure2.data_processing.common import (
    load_config,
    load_study_dates,
    misc_dir,
    restrict_analysis_dates,
)

PATIENT_COLUMNS = (
    "patient_id",
    "Patient",
    "patient",
    "participant_id",
    "participant",
    "pt_id",
)

DATE_COLUMNS = (
    "Date",
    "date",
    "summary_date",
    "calendar_date",
)

MET_VALUE_COLUMNS = (
    "met",
    "MET",
    "value",
    "met_value",
)

MET_BIN_COLUMNS = (
    "tod_bin",
    "time_of_day_bin",
    "minute_of_day",
    "time_bin",
    "bin",
)

DROP_COLUMN_TOKENS = (
    "readiness",
    "stress",
    "resilience",
    "timestamp",
    "timezone",
    "utc_offset",
    "source_file",
    "recording",
    "session",
    "device",
    "firmware",
    "email",
    "ring_id",
    "user_id",
    "lfp",
    "stimulation",
    "stim_",
    "dayr2",
    "r2_",
    "days_since",
    "days_from",
)


@dataclass(frozen=True)
class CircadianConfig:
    minimum_met: float = 0.9
    flatline_value: float = 0.9
    flatline_hours: float = 6.0

    minimum_valid_hours_per_day: float = 18.0
    maximum_interpolation_gap_minutes: int = 120

    rhythm_bin_minutes: int = 15
    rhythm_window_days: int = 7
    minimum_rhythm_days: int = 3


def _num(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce")


def _as_date(values: pd.Series) -> pd.Series:
    dates = pd.to_datetime(values, errors="coerce")

    if isinstance(dates.dtype, pd.DatetimeTZDtype):
        dates = dates.dt.tz_convert(None)

    return dates.dt.normalize()


def _norm(value: object) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).lower(),
    ).strip("_")


def _first_column(
    columns: Iterable[object],
    candidates: Iterable[str],
) -> str | None:
    lookup = {_norm(column): str(column) for column in columns}

    for candidate in candidates:
        match = lookup.get(_norm(candidate))

        if match is not None:
            return match

    return None


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".parquet", ".parq"}:
        return pd.read_parquet(path)

    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)

    raise ValueError(f"Unsupported table format: {path}")


# ============================================================
# Daily Oura features
# ============================================================
def load_daily_oura_features(
    path: Path,
    *,
    patient_id: str,
) -> pd.DataFrame:
    """Load one canonical daily Oura table."""
    if not path.exists():
        raise FileNotFoundError(f"Daily Oura feature table not found: {path}")

    raw = _read_table(path)

    if raw.empty:
        raise ValueError(f"Daily Oura table is empty: {path}")

    patient_column = _first_column(
        raw.columns,
        PATIENT_COLUMNS,
    )
    date_column = _first_column(
        raw.columns,
        DATE_COLUMNS,
    )

    if date_column is None:
        raise ValueError(f"{path} must contain a date column.")

    daily = raw.copy()
    daily["Date"] = _as_date(daily[date_column])

    if patient_column is None:
        daily["patient_id"] = patient_id
    else:
        daily["patient_id"] = daily[patient_column].astype(str)

    daily = daily[daily["patient_id"].eq(patient_id)].dropna(subset=["Date"]).copy()

    identifiers = {
        patient_column,
        date_column,
        "patient_id",
        "Date",
    }

    numeric_columns: list[str] = []

    for column in daily.columns:
        if column in identifiers:
            continue

        key = _norm(column)

        if any(token in key for token in DROP_COLUMN_TOKENS):
            continue

        numeric = _num(daily[column])

        if numeric.notna().sum() == 0:
            continue

        daily[column] = numeric
        numeric_columns.append(column)

    if not numeric_columns:
        raise ValueError(f"No numeric daily Oura variables found in {path}.")

    daily = (
        daily[
            [
                "patient_id",
                "Date",
                *numeric_columns,
            ]
        ]
        .groupby(
            ["patient_id", "Date"],
            as_index=False,
        )
        .mean(numeric_only=True)
        .sort_values("Date")
        .reset_index(drop=True)
    )

    print("[Oura daily]")
    print(f"  source: {path}")
    print(f"  rows: {len(daily)}")
    print(f"  dates: {daily['Date'].min().date()} to {daily['Date'].max().date()}")

    return daily


# ============================================================
# MET matrix loading
# ============================================================
def _parse_date_axis(
    labels: pd.Index,
    *,
    dbs_on_date: pd.Timestamp,
) -> pd.DatetimeIndex | None:
    """
    Parse calendar dates or integer DBS-relative days.

    Numeric labels are checked first to avoid interpreting integer days as
    nanoseconds after {{PRIVATE_VALUE_013}}.
    """
    raw = pd.Index(labels)

    numeric = pd.to_numeric(
        pd.Series(raw, dtype="object"),
        errors="coerce",
    )

    if numeric.notna().mean() >= 0.80:
        finite = numeric.dropna().to_numpy(float)

        if (
            finite.size
            and np.allclose(finite, np.round(finite))
            and np.nanmax(np.abs(finite)) < 10_000
        ):
            return pd.DatetimeIndex(
                [
                    (
                        dbs_on_date + pd.Timedelta(days=int(round(value)))
                        if pd.notna(value)
                        else pd.NaT
                    )
                    for value in numeric
                ]
            ).normalize()

    parsed = pd.to_datetime(
        raw,
        errors="coerce",
    )

    if pd.notna(parsed).mean() < 0.80:
        return None

    parsed = pd.DatetimeIndex(parsed)

    if parsed.tz is not None:
        parsed = parsed.tz_convert(None)

    parsed = parsed.normalize()

    valid_years = pd.Series(parsed.year).between(2000, 2100)

    if valid_years.mean() < 0.80:
        return None

    return parsed


def _long_met_to_matrix(
    table: pd.DataFrame,
) -> pd.DataFrame | None:
    """Convert a long MET table into time-of-day × date form."""
    date_column = _first_column(
        table.columns,
        DATE_COLUMNS,
    )
    value_column = _first_column(
        table.columns,
        MET_VALUE_COLUMNS,
    )
    bin_column = _first_column(
        table.columns,
        MET_BIN_COLUMNS,
    )

    if date_column is None or value_column is None or bin_column is None:
        return None

    long = table[
        [
            date_column,
            bin_column,
            value_column,
        ]
    ].copy()

    long["Date"] = _as_date(long[date_column])
    long["tod_bin"] = _num(long[bin_column])
    long["met"] = _num(long[value_column])

    long = long.dropna(
        subset=[
            "Date",
            "tod_bin",
            "met",
        ]
    )

    if long.empty:
        return None

    long["tod_bin"] = long["tod_bin"].round().astype(int)

    return (
        long.groupby(
            ["Date", "tod_bin"],
            as_index=False,
        )["met"]
        .mean()
        .pivot(
            index="tod_bin",
            columns="Date",
            values="met",
        )
        .sort_index()
        .sort_index(axis=1)
    )


def _is_time_axis_length(length: int) -> bool:
    return (
        length > 0
        and 1440 % length == 0
        and length
        in {
            24,
            48,
            72,
            96,
            144,
            288,
            720,
            1440,
        }
    )


def load_met_matrix(
    path: Path,
    *,
    patient_id: str,
    dbs_on_date: pd.Timestamp,
) -> tuple[pd.DataFrame, int]:
    """Load a time-of-day × calendar-date MET matrix."""
    if not path.exists():
        raise FileNotFoundError(f"Processed MET matrix not found: {path}")

    raw = pd.read_parquet(path)

    if raw.empty:
        raise ValueError(f"MET matrix is empty: {path}")

    patient_column = _first_column(
        raw.columns,
        PATIENT_COLUMNS,
    )

    if patient_column is not None:
        raw[patient_column] = raw[patient_column].astype(str)
        raw = raw[raw[patient_column].eq(patient_id)].copy()

        if raw.empty:
            raise ValueError(f"{path} contains no data for {patient_id}.")

    long_matrix = _long_met_to_matrix(raw)

    if long_matrix is not None:
        matrix = long_matrix
    else:
        matrix = raw.copy()

        serialized_index = _first_column(
            matrix.columns,
            (
                "tod_bin",
                "time_of_day_bin",
                "minute_of_day",
                "index",
                "__index_level_0__",
            ),
        )

        if serialized_index is not None:
            index_values = _num(matrix[serialized_index])

            if index_values.notna().mean() >= 0.80:
                matrix = matrix.drop(columns=[serialized_index])
                matrix.index = index_values.round().astype("Int64")

        column_dates = _parse_date_axis(
            matrix.columns,
            dbs_on_date=dbs_on_date,
        )
        index_dates = _parse_date_axis(
            matrix.index,
            dbs_on_date=dbs_on_date,
        )

        rows_look_like_time = _is_time_axis_length(len(matrix.index))
        columns_look_like_time = _is_time_axis_length(len(matrix.columns))

        if column_dates is not None and rows_look_like_time:
            matrix.columns = column_dates
        elif index_dates is not None and columns_look_like_time:
            matrix.index = index_dates
            matrix = matrix.T
        elif column_dates is not None:
            matrix.columns = column_dates
        elif index_dates is not None:
            matrix.index = index_dates
            matrix = matrix.T
        else:
            raise ValueError("Could not determine the MET matrix orientation.")

    matrix = matrix.apply(
        pd.to_numeric,
        errors="coerce",
    )

    matrix.columns = pd.DatetimeIndex(pd.to_datetime(matrix.columns)).normalize()

    if matrix.columns.duplicated().any():
        matrix = matrix.T.groupby(level=0).mean(numeric_only=True).T

    matrix = matrix.sort_index(axis=1)
    matrix = matrix.reset_index(drop=True)

    n_bins = len(matrix)

    if n_bins <= 0 or 1440 % n_bins != 0:
        raise ValueError(
            f"MET matrix rows must evenly divide 1,440 minutes. Found {n_bins} rows."
        )

    bin_minutes = 1440 // n_bins

    matrix.index = pd.RangeIndex(
        n_bins,
        name="tod_bin",
    )

    complete_dates = pd.date_range(
        matrix.columns.min(),
        matrix.columns.max(),
        freq="D",
    )
    matrix = matrix.reindex(
        columns=complete_dates,
    )

    print("[MET matrix]")
    print(f"  source: {path}")
    print(f"  shape: {matrix.shape}")
    print(f"  resolution: {bin_minutes} minute(s)")
    print(f"  dates: {matrix.columns.min().date()} to {matrix.columns.max().date()}")

    return matrix, bin_minutes


# ============================================================
# Circadian feature computation
# ============================================================
def _clean_met_day(
    values: pd.Series,
    *,
    bin_minutes: int,
    cfg: CircadianConfig,
) -> pd.Series:
    """Remove invalid values and floor runs longer than six hours."""
    cleaned = _num(values)
    cleaned = cleaned.where(cleaned >= cfg.minimum_met)

    flat = cleaned.notna() & np.isclose(
        cleaned.to_numpy(float),
        cfg.flatline_value,
        atol=1e-9,
    )

    threshold = int(cfg.flatline_hours * 60 / bin_minutes)

    groups = (flat != flat.shift(fill_value=False)).cumsum()
    run_lengths = flat.groupby(groups).transform("sum")

    return cleaned.mask(flat & run_lengths.ge(threshold))


def _interpolate_short_gaps(
    values: pd.Series,
    *,
    maximum_gap_bins: int,
) -> pd.Series:
    # A pandas interpolation limit can partly fill a long gap from either end.
    # Gate by the entire missing run so a >2-hour gap remains wholly missing.
    values = _num(values)
    missing = values.isna()
    groups = missing.ne(missing.shift()).cumsum()
    lengths = missing.groupby(groups).transform("sum")
    eligible = missing & lengths.le(maximum_gap_bins)
    filled = values.interpolate(method="linear", limit_area="inside")
    return values.where(~eligible, filled)


def _circular_mean_curve(
    values: np.ndarray,
    window_bins: int,
) -> np.ndarray:
    values = np.asarray(values, dtype=float)

    if values.ndim != 1 or window_bins <= 0 or window_bins > len(values):
        raise ValueError("Invalid circular rolling window.")

    extended = np.concatenate(
        [
            values,
            values[: window_bins - 1],
        ]
    )
    cumulative = np.concatenate(
        [
            [0.0],
            np.cumsum(extended),
        ]
    )

    sums = cumulative[window_bins:] - cumulative[:-window_bins]

    return sums[: len(values)] / window_bins


def _daily_relative_amplitude(
    day: pd.Series,
    *,
    bin_minutes: int,
    cfg: CircadianConfig,
) -> float:
    """Compute daily relative amplitude from M10 and L5."""
    valid_hours = day.notna().sum() * bin_minutes / 60

    if valid_hours < cfg.minimum_valid_hours_per_day:
        return np.nan

    maximum_gap_bins = max(
        1,
        cfg.maximum_interpolation_gap_minutes // bin_minutes,
    )

    filled = _interpolate_short_gaps(
        day,
        maximum_gap_bins=maximum_gap_bins,
    )

    if filled.isna().any():
        return np.nan

    values = filled.to_numpy(float)

    m10_bins = int(round(600 / bin_minutes))
    l5_bins = int(round(300 / bin_minutes))

    m10 = float(
        np.max(
            _circular_mean_curve(
                values,
                m10_bins,
            )
        )
    )
    l5 = float(
        np.min(
            _circular_mean_curve(
                values,
                l5_bins,
            )
        )
    )

    denominator = m10 + l5

    if not np.isfinite(denominator) or denominator <= 0:
        return np.nan

    return float((m10 - l5) / denominator)


def _aggregate_matrix(
    matrix: pd.DataFrame,
    *,
    source_bin_minutes: int,
    target_bin_minutes: int,
) -> pd.DataFrame:
    if target_bin_minutes % source_bin_minutes != 0:
        raise ValueError("Rhythm bin size must be a multiple of the MET resolution.")

    factor = target_bin_minutes // source_bin_minutes

    aggregated = matrix.groupby(np.arange(len(matrix)) // factor).mean(
        numeric_only=True
    )

    return aggregated.reindex(range(1440 // target_bin_minutes))


def _rolling_is_iv(
    matrix: pd.DataFrame,
    *,
    source_bin_minutes: int,
    cfg: CircadianConfig,
) -> pd.DataFrame:
    """Compute IS/IV from complete retained days in each trailing window."""
    binned = _aggregate_matrix(
        matrix,
        source_bin_minutes=source_bin_minutes,
        target_bin_minutes=cfg.rhythm_bin_minutes,
    )

    minimum_valid_bins = int(
        np.ceil(cfg.minimum_valid_hours_per_day * 60 / cfg.rhythm_bin_minutes)
    )

    maximum_gap_bins = max(
        1,
        cfg.maximum_interpolation_gap_minutes // cfg.rhythm_bin_minutes,
    )

    rows: list[dict] = []

    for date in binned.columns:
        date = pd.Timestamp(date).normalize()
        start = date - pd.Timedelta(days=cfg.rhythm_window_days - 1)

        window = binned.loc[
            :,
            (binned.columns >= start) & (binned.columns <= date),
        ].copy()

        valid_days = window.notna().sum(axis=0) >= minimum_valid_bins
        window = window.loc[:, valid_days]

        row = {
            "Date": date,
            "circadian_IS": np.nan,
            "circadian_IV": np.nan,
        }

        if window.shape[1] < cfg.minimum_rhythm_days:
            rows.append(row)
            continue

        filled = window.apply(
            lambda column: _interpolate_short_gaps(
                column,
                maximum_gap_bins=maximum_gap_bins,
            ),
            axis=0,
        )

        # A remaining long or edge gap excludes that day, not the whole week.
        # Keep full daily profiles without extending the interpolation limit.
        filled = filled.loc[:, filled.notna().all(axis=0)]

        if filled.shape[1] < cfg.minimum_rhythm_days:
            rows.append(row)
            continue

        array = filled.to_numpy(float)

        # Column-major flattening preserves chronological day order.
        series = array.ravel(order="F")
        grand_mean = float(series.mean())
        total_ss = float(np.sum((series - grand_mean) ** 2))

        if not np.isfinite(total_ss) or total_ss <= 0:
            rows.append(row)
            continue

        n = series.size
        bins_per_day = array.shape[0]
        mean_profile = array.mean(axis=1)

        row["circadian_IS"] = float(
            n * np.sum((mean_profile - grand_mean) ** 2) / (bins_per_day * total_ss)
        )

        # Do not create an artificial adjacent-bin difference across a missing
        # calendar day when valid days have been removed from the window.
        adjacent = np.ones(n - 1, dtype=bool)
        boundaries = np.arange(1, array.shape[1]) * bins_per_day - 1
        adjacent[boundaries] = (
            pd.DatetimeIndex(filled.columns).to_series().diff().iloc[1:]
            == pd.Timedelta(days=1)
        ).to_numpy()
        if adjacent.any():
            row["circadian_IV"] = float(
                np.mean(np.diff(series)[adjacent] ** 2) / (total_ss / n)
            )

        rows.append(row)

    return pd.DataFrame(rows)


def compute_circadian_features(
    met_matrix_path: Path,
    *,
    patient_id: str,
    dbs_on_date: pd.Timestamp,
    cfg: CircadianConfig,
) -> pd.DataFrame:
    """Compute canonical daily RA, IS, and IV."""
    matrix, bin_minutes = load_met_matrix(
        met_matrix_path,
        patient_id=patient_id,
        dbs_on_date=dbs_on_date,
    )

    matrix = matrix.apply(
        lambda column: _clean_met_day(
            column,
            bin_minutes=bin_minutes,
            cfg=cfg,
        ),
        axis=0,
    )

    daily = pd.DataFrame(
        {
            "patient_id": patient_id,
            "Date": matrix.columns,
            "circadian_RA": [
                _daily_relative_amplitude(
                    matrix[date],
                    bin_minutes=bin_minutes,
                    cfg=cfg,
                )
                for date in matrix.columns
            ],
        }
    )

    daily = daily.merge(
        _rolling_is_iv(
            matrix,
            source_bin_minutes=bin_minutes,
            cfg=cfg,
        ),
        on="Date",
        how="left",
        validate="one_to_one",
    )

    circadian_columns = (
        "circadian_RA",
        "circadian_IS",
        "circadian_IV",
    )

    print("[Circadian features]")

    for column in circadian_columns:
        valid = int(daily[column].notna().sum())
        print(f"  {column}: {valid}/{len(daily)}")

        if valid == 0:
            raise ValueError(f"{column} contains no valid observations.")

    return (
        daily[
            [
                "patient_id",
                "Date",
                *circadian_columns,
            ]
        ]
        .sort_values("Date")
        .reset_index(drop=True)
    )


# ============================================================
# Pipeline
# ============================================================
def build_behavior_df(
    config_path: str | Path = "config.yaml",
) -> pd.DataFrame:
    config = load_config(config_path)

    patient_id = str(config["patient_id"])
    _, dbs_on_date = load_study_dates(config, patient_id)

    results_dir = misc_dir(config)

    paths = config.get("paths", {})

    oura_path = Path(
        paths.get(
            "oura_daily",
            results_dir / "misc" / "oura" / "daily_features.parquet",
        )
    ).expanduser()

    met_matrix_path = Path(
        paths.get(
            "met_matrix",
            results_dir / "misc" / "oura" / "met_matrix.parquet",
        )
    ).expanduser()

    behavior = load_daily_oura_features(
        oura_path,
        patient_id=patient_id,
    )

    circadian = compute_circadian_features(
        met_matrix_path,
        patient_id=patient_id,
        dbs_on_date=dbs_on_date,
        cfg=CircadianConfig(),
    )

    behavior = behavior.merge(
        circadian,
        on=["patient_id", "Date"],
        how="outer",
        validate="one_to_one",
    )
    # All circadian windows are trailing; removing later rows cannot leak
    # future activity into earlier retained dates.
    behavior = restrict_analysis_dates(behavior, "Date", config)

    behavior["day"] = (behavior["Date"] - dbs_on_date).dt.days.astype("Int64")
    behavior["days_since_dbs_on"] = behavior["day"]

    behavior = (
        behavior[behavior["patient_id"].eq(patient_id)]
        .drop_duplicates(["patient_id", "Date"])
        .sort_values("Date")
        .reset_index(drop=True)
    )

    required_circadian = (
        "circadian_RA",
        "circadian_IS",
        "circadian_IV",
    )

    for column in required_circadian:
        if column not in behavior:
            raise AssertionError(f"{column} was lost during the merge.")

        if behavior[column].notna().sum() == 0:
            raise ValueError(f"{column} did not match the behavior date axis.")

    identifiers = [
        "patient_id",
        "Date",
        "day",
        "days_since_dbs_on",
    ]
    features = sorted(
        column for column in behavior.columns if column not in identifiers
    )

    behavior = behavior[
        [
            *identifiers,
            *features,
        ]
    ]

    output_dir = results_dir / "misc" / "associations"
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_dir / "daily_behavior.csv"
    behavior.to_csv(
        output_path,
        index=False,
    )

    print(f"[saved] {output_path}")
    print(f"[rows] {len(behavior)}")
    print(f"[features] {len(features)}")

    return behavior


if __name__ == "__main__":
    build_behavior_df()
