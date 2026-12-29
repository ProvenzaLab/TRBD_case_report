"""Extract one patient's clinical visits and outcome scores from the study workbook."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from figure2.data_processing.common import (
    load_config,
    misc_dir,
    restrict_analysis_dates,
)

from .corrections import apply_clinical_score_overrides

DEFAULT_WORKBOOK_PATTERN = "DBS in TRBD Clinical Outcomes Master Database*.xlsx"

PATIENT_ID = "patient_id"
DATE = "date"
DAYS_SINCE_DBS_ON = "days_since_dbs_on"
DAYS_SINCE_IMPLANTATION = "days_since_implantation"
VISIT_NAME = "visit_name"
VISIT_NUMBER = "visit_number"
TIMEPOINT = "timepoint"
LENGTH_OF_TREATMENT = "length_of_treatment"
MEASURE = "measure"
VALUE = "value"


def clean_string(value: Any) -> str | None:
    """Return a stripped string or None for missing/empty values."""
    if pd.isna(value):
        return None

    cleaned = str(value).strip()
    return cleaned if cleaned else None


def parse_date(value: Any) -> pd.Timestamp:
    """Parse a value as a normalized pandas timestamp."""
    parsed = pd.to_datetime(value, errors="coerce")

    if pd.isna(parsed):
        return pd.NaT

    return pd.Timestamp(parsed).normalize()


def parse_numeric(value: Any) -> float | None:
    """Parse a numeric Excel value, returning None when parsing fails."""
    if pd.isna(value):
        return None

    parsed = pd.to_numeric(value, errors="coerce")

    if pd.isna(parsed):
        return None

    return float(parsed)


def find_latest_trbd_master_file(
    clinical_dir: str | Path,
    pattern: str = DEFAULT_WORKBOOK_PATTERN,
) -> Path:
    """Find the most recently modified TRBD clinical master workbook."""
    clinical_dir = Path(clinical_dir).expanduser()

    if not clinical_dir.exists():
        raise FileNotFoundError(f"Clinical scores directory not found: {clinical_dir}")

    matching_files = [
        path
        for path in clinical_dir.glob(pattern)
        if path.is_file() and not path.name.startswith("~$")
    ]

    if not matching_files:
        raise FileNotFoundError(
            f"No workbook matching {pattern!r} found in {clinical_dir}"
        )

    return max(matching_files, key=lambda path: path.stat().st_mtime)


def _find_row_index(df: pd.DataFrame, label: str) -> int:
    """Find the row whose first-column value exactly matches a label."""
    first_column = df.iloc[:, 0].map(clean_string)
    matches = first_column[first_column == label].index

    if len(matches) == 0:
        raise ValueError(f"Could not find row labeled {label!r}.")

    return int(matches[0])


def _find_visit_column(
    visit_names: list[str | None],
    target: str,
) -> int:
    """Return the zero-based visit offset for an exact visit name."""
    for index, visit_name in enumerate(visit_names):
        if visit_name == target:
            return index

    raise ValueError(f"Could not find visit column {target!r}.")


def parse_patient_sheet(
    workbook_path: str | Path,
    patient_id: str,
) -> pd.DataFrame:
    """
    Parse one patient worksheet into long-format clinical score data.

    The worksheet is expected to contain:
    - patient and visit names in row 0;
    - rows labeled Visit #, Time Point, Length of Treatment, and Date;
    - a row labeled Clinical Measures/Data followed by clinical measures.
    """
    workbook_path = Path(workbook_path)

    raw = pd.read_excel(
        workbook_path,
        sheet_name=patient_id,
        header=None,
    )

    sheet_patient_id = clean_string(raw.iloc[0, 0]) or patient_id

    if sheet_patient_id.upper() != patient_id.upper():
        raise ValueError(
            f"Requested patient {patient_id}, but worksheet identifies "
            f"the patient as {sheet_patient_id}."
        )

    visit_names = [clean_string(value) for value in raw.iloc[0, 1:].tolist()]

    visit_number_row = _find_row_index(raw, "Visit #")
    timepoint_row = _find_row_index(raw, "Time Point")
    length_row = _find_row_index(raw, "Length of Treatment")
    date_row = _find_row_index(raw, "Date")
    measure_start_row = _find_row_index(raw, "Clinical Measures/Data") + 1

    visit_numbers = raw.iloc[visit_number_row, 1:].tolist()
    timepoints = raw.iloc[timepoint_row, 1:].tolist()
    treatment_lengths = raw.iloc[length_row, 1:].tolist()
    dates = [parse_date(value) for value in raw.iloc[date_row, 1:].tolist()]

    dbs_activation_column = _find_visit_column(
        visit_names,
        "DBS Activation",
    )
    implantation_column = _find_visit_column(
        visit_names,
        "Implantation",
    )

    dbs_activation_date = dates[dbs_activation_column]
    implantation_date = dates[implantation_column]

    if pd.isna(dbs_activation_date):
        raise ValueError(f"{patient_id}: DBS Activation date is missing.")

    if pd.isna(implantation_date):
        raise ValueError(f"{patient_id}: Implantation date is missing.")

    rows: list[dict[str, Any]] = [
        {
            PATIENT_ID: patient_id,
            DATE: implantation_date,
            DAYS_SINCE_DBS_ON: int((implantation_date - dbs_activation_date).days),
            DAYS_SINCE_IMPLANTATION: 0,
            VISIT_NAME: "Implantation",
            VISIT_NUMBER: visit_numbers[implantation_column],
            TIMEPOINT: clean_string(timepoints[implantation_column]),
            LENGTH_OF_TREATMENT: clean_string(treatment_lengths[implantation_column]),
            MEASURE: None,
            VALUE: None,
        },
        {
            PATIENT_ID: patient_id,
            DATE: dbs_activation_date,
            DAYS_SINCE_DBS_ON: 0,
            DAYS_SINCE_IMPLANTATION: int(
                (dbs_activation_date - implantation_date).days
            ),
            VISIT_NAME: "DBS Activation",
            VISIT_NUMBER: visit_numbers[dbs_activation_column],
            TIMEPOINT: clean_string(timepoints[dbs_activation_column]),
            LENGTH_OF_TREATMENT: clean_string(treatment_lengths[dbs_activation_column]),
            MEASURE: None,
            VALUE: None,
        },
    ]

    for row_index in range(measure_start_row, len(raw)):
        measure_name = clean_string(raw.iloc[row_index, 0])

        if measure_name is None:
            continue

        for visit_offset, visit_name in enumerate(visit_names):
            visit_date = dates[visit_offset]
            value = parse_numeric(raw.iloc[row_index, visit_offset + 1])

            if pd.isna(visit_date) or value is None:
                continue

            rows.append(
                {
                    PATIENT_ID: patient_id,
                    DATE: visit_date,
                    DAYS_SINCE_DBS_ON: int((visit_date - dbs_activation_date).days),
                    DAYS_SINCE_IMPLANTATION: int((visit_date - implantation_date).days),
                    VISIT_NAME: visit_name,
                    VISIT_NUMBER: visit_numbers[visit_offset],
                    TIMEPOINT: clean_string(timepoints[visit_offset]),
                    LENGTH_OF_TREATMENT: clean_string(treatment_lengths[visit_offset]),
                    MEASURE: measure_name,
                    VALUE: value,
                }
            )

    columns = [
        PATIENT_ID,
        DATE,
        DAYS_SINCE_DBS_ON,
        DAYS_SINCE_IMPLANTATION,
        VISIT_NAME,
        VISIT_NUMBER,
        TIMEPOINT,
        LENGTH_OF_TREATMENT,
        MEASURE,
        VALUE,
    ]

    clinical_data = pd.DataFrame(rows, columns=columns)

    if clinical_data.empty:
        raise ValueError(
            f"No numeric clinical measures were extracted for {patient_id}."
        )

    return clinical_data.sort_values(
        [DATE, MEASURE],
        ignore_index=True,
    )


def prepare_panel_a(
    config_path: str | Path = "config.yaml",
    save: bool = True,
    *,
    from_cache: bool = False,
) -> pd.DataFrame:
    """Load, prepare, and optionally save clinical data for Panel A."""
    config = load_config(config_path)

    patient_id = str(config["patient_id"])
    clinical_dir = config["paths"]["trbd_clinical_scores_dir"]

    panel_dir = misc_dir(config) / "misc" / "clinical"
    if save:
        panel_dir.mkdir(parents=True, exist_ok=True)
    source_path = panel_dir / "clinical_scores_source.csv"
    if from_cache:
        cached_path = (
            source_path if source_path.exists() else panel_dir / "clinical_scores.csv"
        )
        clinical_data = pd.read_csv(cached_path)
        provenance = f"saved clinical input: {cached_path}"
    else:
        workbook_path = find_latest_trbd_master_file(clinical_dir)
        clinical_data = parse_patient_sheet(workbook_path, patient_id)
        provenance = str(workbook_path)
    if save and (not from_cache or not source_path.exists()):
        clinical_data.to_csv(source_path, index=False)
    clinical_data, corrections = apply_clinical_score_overrides(clinical_data, config)
    clinical_data = restrict_analysis_dates(clinical_data, DATE, config)

    if save:
        output_path = panel_dir / "clinical_scores.csv"
        clinical_data.to_csv(output_path, index=False)
        corrections.to_csv(panel_dir / "clinical_score_corrections.csv", index=False)
        print(f"[Panel A] Saved data: {output_path}")

    print(f"[Panel A] Patient: {patient_id}")
    print(f"[Panel A] Source: {provenance}")
    print(f"[Panel A] Extracted rows: {len(clinical_data)}")

    return clinical_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-cache", action="store_true")
    prepare_panel_a(from_cache=parser.parse_args().from_cache)
