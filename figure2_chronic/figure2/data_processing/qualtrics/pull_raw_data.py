"""Build Figure 2 PHQ-8 and ASRM totals from the mounted datalake.

Expected source layout::

    DATALAKE_ROOT/PATIENT/qualtrics/SURVEY/YEAR/*.csv

The patient folder is authoritative. Every CSV response is parsed, repeated
copies are deduplicated by Qualtrics response ID (or a deterministic content
hash when the ID is missing), and the newest copy is retained. ``SC0`` is the
fixed total-score column for both surveys and is intentionally not configurable.

Output
------
results/misc/qualtrics/qualtrics_scores.csv
    One row per patient, instrument, and calendar date.
results/misc/qualtrics/metadata.json
    Non-identifying discovery, parsing, and deduplication counts.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from figure2.data_processing.common import (
    datalake_project_root,
    load_config,
    load_study_dates,
    misc_dir,
    restrict_analysis_dates,
)

SCORE_COLUMN = "SC0"

PATIENT_COLUMNS = (
    "RecipientFirstName",
    "Recipient First Name",
    "Recipient FirstName",
    "ContactID",
    "Patient",
    "patient_id",
    "participant",
    "participant_id",
)

# InputDate is handled separately because it can be missing for some responses.
DATE_COLUMNS = (
    "RecordedDate",
    "Recorded Date",
    "EndDate",
    "End Date",
    "StartDate",
    "Start Date",
    "Date",
    "date",
    "Timestamp",
    "timestamp",
)

INPUT_DATE_COLUMNS = ("InputDate", "Input Date")
RESPONSE_ID_COLUMNS = ("ResponseId", "Response ID", "QR")
LAST_MODIFIED_COLUMNS = ("LastModifiedDate", "Last Modified Date")


@dataclass(frozen=True)
class InstrumentSpec:
    """Folder name and valid total-score range for one questionnaire."""

    name: str
    minimum: float
    maximum: float


INSTRUMENTS = (
    InstrumentSpec("PHQ-8", 0.0, 24.0),
    InstrumentSpec("ASRM", 0.0, 20.0),
)


def _norm(value: object) -> str:
    """Return a case-insensitive, punctuation-insensitive column key."""
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _first_column(
    columns: pd.Index,
    candidates: tuple[str, ...],
) -> str | None:
    """Resolve the first candidate present in a table."""
    lookup = {_norm(column): str(column) for column in columns}
    return next(
        (
            lookup[_norm(candidate)]
            for candidate in candidates
            if _norm(candidate) in lookup
        ),
        None,
    )


def _parse_date(value: object) -> pd.Timestamp:
    """Parse a Qualtrics timestamp without shifting its calendar date."""
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return pd.NaT

    timestamp = pd.Timestamp(parsed)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_localize(None)
    return timestamp.normalize()


def _generated_response_id(row: pd.Series) -> str:
    """Build a stable ID for a response that lacks a Qualtrics response ID."""
    values = [
        f"{column}={str(row.get(column, '')).strip()}"
        for column in sorted(row.index.astype(str))
    ]
    digest = hashlib.sha256("\x1f".join(values).encode("utf-8")).hexdigest()[:20]
    return f"GENERATED_{digest}"


def _instrument_directory(
    datalake_root: Path,
    patient_id: str,
    instrument: str,
) -> Path:
    """Resolve one survey directory case-insensitively."""
    qualtrics_dir = datalake_root / patient_id / "qualtrics"
    if not qualtrics_dir.is_dir():
        raise FileNotFoundError(
            f"Qualtrics directory not found for {patient_id}: {qualtrics_dir}"
        )

    matches = [
        child
        for child in qualtrics_dir.iterdir()
        if child.is_dir() and child.name.casefold() == instrument.casefold()
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {instrument!r} directory under "
            f"{qualtrics_dir}; found {len(matches)}."
        )
    return matches[0]


def discover_qualtrics_files(
    datalake_root: str | Path,
    *,
    patient_id: str,
    instrument: str,
) -> list[Path]:
    """Discover every CSV in ``PATIENT/qualtrics/SURVEY/YEAR``."""
    root = Path(datalake_root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Qualtrics datalake root not found: {root}")

    instrument_dir = _instrument_directory(root, patient_id, instrument)
    year_dirs = sorted(
        path
        for path in instrument_dir.iterdir()
        if path.is_dir() and len(path.name) == 4 and path.name.isdigit()
    )
    paths = sorted(
        path
        for year_dir in year_dirs
        for path in year_dir.glob("*.csv")
        if path.is_file() and not path.name.startswith("._")
    )
    if not paths:
        raise FileNotFoundError(
            f"No Qualtrics CSV entries found under {instrument_dir}/YEAR/."
        )
    return paths


def normalize_qualtrics_export(
    raw: pd.DataFrame,
    *,
    instrument: InstrumentSpec,
    patient_id: str,
    source_path: str | Path = "<memory>",
    source_modified_time: object = pd.NaT,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize all valid response rows from one datalake CSV.

    The containing patient folder supplies ``patient_id``. A participant column,
    when present, is recorded only for audit because direct Qualtrics identifiers
    are not required to route datalake entries.
    """
    if raw.empty:
        raise ValueError(f"{instrument.name}: Qualtrics CSV is empty.")

    patient_column = _first_column(raw.columns, PATIENT_COLUMNS)
    recorded_date_column = _first_column(raw.columns, DATE_COLUMNS)
    input_date_column = _first_column(raw.columns, INPUT_DATE_COLUMNS)
    score_column = _first_column(raw.columns, (SCORE_COLUMN,))
    response_id_column = _first_column(raw.columns, RESPONSE_ID_COLUMNS)
    modified_column = _first_column(raw.columns, LAST_MODIFIED_COLUMNS)

    missing = []
    if recorded_date_column is None and input_date_column is None:
        missing.append("response date")
    if score_column is None:
        missing.append(f"score {SCORE_COLUMN!r}")
    if missing:
        raise ValueError(
            f"{instrument.name}: missing {', '.join(missing)} column(s). "
            f"Available columns: {list(raw.columns)[:40]}"
        )

    if recorded_date_column is None:
        recorded_dates = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
    else:
        recorded_dates = raw[recorded_date_column].map(_parse_date)
    if input_date_column is not None:
        input_dates = raw[input_date_column].map(_parse_date)
        dates = input_dates.where(input_dates.notna(), recorded_dates)
    else:
        dates = recorded_dates

    values = pd.to_numeric(raw[score_column], errors="coerce")
    valid = dates.notna() & values.notna()
    if not valid.any():
        raise ValueError(
            f"{instrument.name}: no response row with a valid date and {SCORE_COLUMN}."
        )

    response = pd.DataFrame(
        {
            "patient_id": patient_id,
            "date": dates.loc[valid],
            "value": values.loc[valid],
        }
    )
    response["instrument"] = instrument.name
    response["source"] = "Qualtrics"
    response["source_file"] = str(source_path)
    response["source_row"] = response.index.astype(int)
    response["source_modified_time"] = pd.to_datetime(
        source_modified_time,
        errors="coerce",
        utc=True,
    )

    if response_id_column is None:
        provided_id = pd.Series(pd.NA, index=response.index, dtype="string")
    else:
        provided_id = (
            raw.loc[valid, response_id_column]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )
    generated_id = raw.loc[valid].apply(_generated_response_id, axis=1)
    response["missing_response_id"] = provided_id.isna()
    response["response_id"] = provided_id.fillna(generated_id)
    response["response_key"] = (
        response["patient_id"].astype(str)
        + "|"
        + response["instrument"].astype(str)
        + "|"
        + response["response_id"].astype(str)
    )

    if modified_column is None:
        response["last_modified_at"] = pd.Series(
            pd.NaT,
            index=response.index,
            dtype="datetime64[ns, UTC]",
        )
    else:
        response["last_modified_at"] = pd.to_datetime(
            raw.loc[valid, modified_column],
            errors="coerce",
            utc=True,
        )

    outside_range = ~response["value"].between(
        instrument.minimum,
        instrument.maximum,
        inclusive="both",
    )
    if outside_range.any():
        observed = sorted(response.loc[outside_range, "value"].unique().tolist())
        raise ValueError(
            f"{instrument.name}: score(s) outside the expected "
            f"{instrument.minimum:g}-{instrument.maximum:g} range: {observed}"
        )

    metadata = {
        "source_file": Path(source_path).name,
        "patient_column": patient_column,
        "recorded_date_column": recorded_date_column,
        "input_date_column": input_date_column,
        "response_id_column": response_id_column,
        "last_modified_column": modified_column,
        "score_column": score_column,
        "valid_response_rows": int(len(response)),
        "missing_response_ids": int(response["missing_response_id"].sum()),
    }
    return response.reset_index(drop=True), metadata


def aggregate_qualtrics_responses(
    responses: pd.DataFrame,
    *,
    dbs_on_date: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deduplicate response copies and aggregate retained entries by date."""
    if responses.empty:
        raise ValueError("No Qualtrics responses were available to aggregate.")

    copy_counts = (
        responses.groupby("response_key", dropna=False).size().rename("n_source_copies")
    )
    deduplicated = responses.merge(copy_counts, on="response_key", how="left")
    deduplicated = (
        deduplicated.sort_values(
            [
                "response_key",
                "last_modified_at",
                "source_modified_time",
                "source_file",
                "source_row",
            ],
            na_position="first",
        )
        .drop_duplicates("response_key", keep="last")
        .reset_index(drop=True)
    )

    daily = (
        deduplicated.groupby(
            ["patient_id", "date", "instrument", "source"],
            as_index=False,
        )
        .agg(
            value=("value", "mean"),
            n_submissions=("response_key", "size"),
            n_source_copies=("n_source_copies", "sum"),
        )
        .sort_values(["date", "instrument"])
        .reset_index(drop=True)
    )
    daily["days_since_dbs_on"] = (daily["date"] - dbs_on_date).dt.days.astype(int)
    return daily, deduplicated


def prepare_qualtrics(
    config_path: str | Path = "config.yaml",
    *,
    save: bool = True,
) -> pd.DataFrame:
    """Discover, normalize, deduplicate, and save PHQ-8 and ASRM totals."""
    config_path = Path(config_path)
    config = load_config(config_path)
    patient_id = str(config["patient_id"])
    _, dbs_on_date = load_study_dates(config, patient_id)
    datalake_root = datalake_project_root(config)

    response_parts: list[pd.DataFrame] = []
    file_metadata: dict[str, list[dict[str, Any]]] = {}

    for instrument in INSTRUMENTS:
        paths = discover_qualtrics_files(
            datalake_root,
            patient_id=patient_id,
            instrument=instrument.name,
        )
        instrument_metadata: list[dict[str, Any]] = []

        for source_path in paths:
            try:
                raw = pd.read_csv(
                    source_path,
                    dtype="string",
                    encoding="utf-8-sig",
                    keep_default_na=False,
                )
                modified_time = pd.Timestamp(
                    source_path.stat().st_mtime,
                    unit="s",
                    tz="UTC",
                )
                responses, metadata = normalize_qualtrics_export(
                    raw,
                    instrument=instrument,
                    patient_id=patient_id,
                    source_path=source_path,
                    source_modified_time=modified_time,
                )
            except Exception as error:
                raise RuntimeError(
                    f"Failed to process Qualtrics entry: {source_path}"
                ) from error

            response_parts.append(responses)
            instrument_metadata.append(metadata)

        file_metadata[instrument.name] = instrument_metadata

    all_responses = pd.concat(response_parts, ignore_index=True)
    scores, deduplicated = aggregate_qualtrics_responses(
        all_responses,
        dbs_on_date=dbs_on_date,
    )
    scores = restrict_analysis_dates(scores, "date", config)

    metadata = []
    for instrument in INSTRUMENTS:
        parsed_files = file_metadata[instrument.name]
        retained = deduplicated[deduplicated["instrument"].eq(instrument.name)]
        daily = scores[scores["instrument"].eq(instrument.name)]
        metadata.append(
            {
                "instrument": instrument.name,
                "score_column": SCORE_COLUMN,
                "files_discovered": len(parsed_files),
                "valid_response_rows": sum(
                    item["valid_response_rows"] for item in parsed_files
                ),
                "unique_responses": int(len(retained)),
                "duplicate_source_copies": int(
                    retained["n_source_copies"].sum() - len(retained)
                ),
                "responses_missing_id": int(retained["missing_response_id"].sum()),
                "daily_rows": int(len(daily)),
            }
        )

    if save:
        output_dir = misc_dir(config) / "misc" / "qualtrics"
        output_dir.mkdir(parents=True, exist_ok=True)
        scores_path = output_dir / "qualtrics_scores.csv"
        metadata_path = output_dir / "metadata.json"
        scores.to_csv(scores_path, index=False)
        metadata_path.write_text(
            json.dumps(
                {
                    "patient_id": patient_id,
                    "source_layout": "PATIENT/qualtrics/SURVEY/YEAR/*.csv",
                    "score_column": SCORE_COLUMN,
                    "same_day_rule": "mean",
                    "instruments": metadata,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[Qualtrics] Saved data: {scores_path}")
        print(f"[Qualtrics] Saved metadata: {metadata_path}")

    counts = scores.groupby("instrument").size().to_dict()
    print(f"[Qualtrics] Patient: {patient_id}")
    print(f"[Qualtrics] Datalake root: {datalake_root}")
    print(f"[Qualtrics] Daily observations: {counts}")
    return scores


if __name__ == "__main__":
    prepare_qualtrics()
