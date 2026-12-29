"""Extract item-level MADRS/YMRS scores without changing the main analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from figure2.data_processing.common import (
    analysis_end_date,
    clinical_response,
    load_config,
    load_key_dates,
    load_study_dates,
    restrict_analysis_dates,
)

from .pull_raw_data import (
    clean_string,
    find_latest_trbd_master_file,
    parse_date,
    parse_numeric,
    parse_patient_sheet,
)

SCALES = ("MADRS", "YMRS")
METADATA_ROWS = ("Visit #", "Time Point", "Length of Treatment", "Date")


def output_dir(config: dict) -> Path:
    """Clinical items are shared between hemispheres; save only one supplement."""
    base = Path(config.get("paths", {}).get("results_dir", "results")).expanduser()
    return base / "supplementary" / "clinical_subscores"


def _row(raw: pd.DataFrame, label: str, *, required: bool = True) -> int | None:
    labels = raw.iloc[:, 0].map(lambda x: (clean_string(x) or "").casefold())
    matches = labels.index[labels.eq(label.casefold())].tolist()
    if len(matches) > 1 or (required and not matches):
        raise ValueError(f"Expected one row labeled {label!r}; found {len(matches)}.")
    return matches[0] if matches else None


def parse_visit_date(value: object) -> pd.Timestamp:
    """Reject ancient Excel placeholders, including unpadded cached ISO years.

    Pandas can represent year 1 at microsecond resolution, and can reinterpret
    its CSV representation, '1-11-01', as a modern two-digit-year date. Neither
    belongs in this modern clinical study. Do not guess a replacement date.
    """
    if isinstance(value, str) and re.fullmatch(r"\d{1,3}-\d{2}-\d{2}", value.strip()):
        return pd.NaT
    date = parse_date(value)
    return pd.NaT if pd.isna(date) or date.year < 1900 else date


def parse_scale_sheet(
    raw: pd.DataFrame,
    scale: str,
    patient_id: str,
    dbs_on: pd.Timestamp,
    implantation: pd.Timestamp,
) -> pd.DataFrame:
    """Parse the existing visits-across-columns layout, retaining missing items.

    The first row contains visit names. The first column contains metadata,
    then item names, then a final total row. Duplicate-date visits stay separate.
    Source row/column coordinates are one-based Excel coordinates.
    """
    if scale not in SCALES or raw.empty or raw.shape[1] < 2:
        raise ValueError(f"Invalid or empty {scale} sheet.")
    identity = clean_string(raw.iloc[0, 0]) or ""
    if (
        re.fullmatch(r"TRBD\d+", identity, flags=re.I)
        and identity.casefold() != patient_id.casefold()
    ):
        raise ValueError(f"Sheet identifies {identity}, not {patient_id}.")
    metadata = {
        name: _row(raw, name, required=name == "Date") for name in METADATA_ROWS
    }
    start = max(index for index in metadata.values() if index is not None) + 1
    marker = _row(raw, "Clinical Measures/Data", required=False)
    if marker is not None:
        start = max(start, marker + 1)
    rows = [i for i in range(start, len(raw)) if clean_string(raw.iloc[i, 0])]
    # Some sheets repeat the instrument name above the item rows.
    while rows and str(raw.iloc[rows[0], 0]).strip().casefold() == scale.casefold():
        rows.pop(0)
    if len(rows) < 2:
        raise ValueError(f"{scale}: no item rows followed by a total row.")
    total_label = str(raw.iloc[rows[-1], 0]).strip()
    if (
        "total" not in total_label.casefold()
        and total_label.casefold() != scale.casefold()
    ):
        raise ValueError(
            f"{scale}: final labeled row must be the total, got {total_label!r}."
        )
    labels = [str(raw.iloc[i, 0]).strip() for i in rows[:-1]]
    if len(set(labels)) != len(labels):
        raise ValueError(
            f"{scale}: duplicate item names; make the source labels unique."
        )
    records = []
    excluded = []
    for column in range(1, raw.shape[1]):
        original_date = raw.iloc[metadata["Date"], column]
        date = parse_visit_date(original_date)
        if pd.isna(date):
            if clean_string(original_date) is not None:
                excluded.append(
                    {
                        "measure": scale,
                        "source_column": column + 1,
                        "date": str(original_date),
                    }
                )
            continue
        visit = clean_string(raw.iloc[0, column])
        for order, row in enumerate(rows, start=1):
            value = parse_numeric(raw.iloc[row, column])
            is_total = row == rows[-1]
            maximum = 6 if scale == "MADRS" else 8
            if value is not None and (
                not np.isfinite(value)
                or value < 0
                or (not is_total and value > maximum)
            ):
                raise ValueError(
                    f"{scale}: invalid score in row {row + 1}, column {column + 1}."
                )
            record = {
                "patient_id": patient_id,
                "date": date,
                "days_since_dbs_on": int((date - dbs_on).days),
                "days_since_implantation": int((date - implantation).days),
                "visit_name": visit,
                "measure": scale,
                "item": str(raw.iloc[row, 0]).strip(),
                "item_order": order,
                "value": np.nan if value is None else value,
                "is_total": is_total,
                "source_sheet": scale,
                "source_row": row + 1,
                "source_column": column + 1,
            }
            for label, name in (
                ("Visit #", "visit_number"),
                ("Time Point", "timepoint"),
                ("Length of Treatment", "length_of_treatment"),
            ):
                index = metadata[label]
                record[name] = (
                    None if index is None else clean_string(raw.iloc[index, column])
                )
            records.append(record)
    if not records:
        raise ValueError(f"{scale}: no visits with valid dates.")
    result = pd.DataFrame(records)
    result.attrs["excluded_invalid_date_visits"] = excluded
    return result


def read_item_workbook(
    path: Path, patient_id: str, dbs_on: pd.Timestamp, implantation: pd.Timestamp
) -> pd.DataFrame:
    """Read only the two requested sheets; never modify the workbook."""
    with pd.ExcelFile(path) as workbook:
        sheets = {name.strip().casefold(): name for name in workbook.sheet_names}
        frames = []
        for scale in SCALES:
            if scale.casefold() not in sheets:
                raise ValueError(f"{path.name}: missing {scale} sheet.")
            raw = pd.read_excel(
                workbook, sheet_name=sheets[scale.casefold()], header=None
            )
            frames.append(
                parse_scale_sheet(raw, scale, patient_id, dbs_on, implantation)
            )
    result = pd.concat(frames, ignore_index=True)
    result.attrs["excluded_invalid_date_visits"] = [
        record
        for frame in frames
        for record in frame.attrs["excluded_invalid_date_visits"]
    ]
    return result


def check_totals(source: pd.DataFrame) -> pd.DataFrame:
    """Compare complete item sums with recorded totals; never rescale items."""
    checks = []
    for (scale, column), visit in source.groupby(
        ["measure", "source_column"], sort=False
    ):
        items = visit.loc[~visit["is_total"], "value"]
        total = visit.loc[visit["is_total"], "value"].iloc[0]
        summed = items.sum(min_count=len(items))
        status = "incomplete"
        if pd.notna(summed) and pd.notna(total):
            status = (
                "matched"
                if np.isclose(summed, total, atol=1e-8, rtol=0)
                else "mismatch"
            )
        checks.append(
            {
                "measure": scale,
                "source_column": column,
                "date": visit["date"].iloc[0],
                "visit_name": visit["visit_name"].iloc[0],
                "valid_items": items.notna().sum(),
                "expected_items": len(items),
                "item_sum": summed,
                "recorded_total": total,
                "status": status,
            }
        )
    return pd.DataFrame(checks)


def _study_dates(config: dict, patient_id: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    try:
        implantation, dbs_on = load_study_dates(config, patient_id)
        return dbs_on, implantation
    except FileNotFoundError:
        directory = config["paths"]["trbd_clinical_scores_dir"]
        master = find_latest_trbd_master_file(directory)
        clinical = parse_patient_sheet(master, patient_id)
        return load_key_dates(clinical, patient_id)


def prepare_subscores(
    config_path: str | Path = "config.yaml",
    *,
    workbook_path: str | Path | None = None,
    from_cache: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Write separate supplement inputs, checking both scales before any writes."""
    if from_cache and workbook_path is not None:
        raise ValueError("Choose --workbook or --from-cache, not both.")
    config = load_config(config_path)
    patient = str(config["patient_id"])
    destination = output_dir(config)
    if from_cache:
        metadata = json.loads((destination / "extraction_metadata.json").read_text())
        if metadata["patient_id"] != patient:
            raise ValueError("Cached item scores belong to a different patient.")
        source = pd.read_csv(
            destination / "clinical_subscores_source.csv",
            dtype={
                name: "str"
                for name in (
                    "patient_id",
                    "visit_name",
                    "measure",
                    "item",
                    "source_sheet",
                    "visit_number",
                    "timepoint",
                    "length_of_treatment",
                )
            },
        )
        dbs_on, implantation = (
            pd.Timestamp(metadata[key]) for key in ("dbs_on", "implantation")
        )
    else:
        directory = config["paths"]["trbd_clinical_scores_dir"]
        workbook = (
            Path(workbook_path).expanduser()
            if workbook_path
            else find_latest_trbd_master_file(
                directory, pattern=f"{patient} Data*.xlsx"
            )
        )
        dbs_on, implantation = _study_dates(config, patient)
        source = read_item_workbook(workbook, patient, dbs_on, implantation)
        metadata = {
            "patient_id": patient,
            "workbook": str(workbook.resolve()),
            "workbook_sha256": hashlib.sha256(workbook.read_bytes()).hexdigest(),
            "dbs_on": dbs_on.date().isoformat(),
            "implantation": implantation.date().isoformat(),
        }
    dated = source.copy()
    dated["date"] = source["date"].map(parse_visit_date)
    rejected = (
        source.loc[
            dated["date"].isna(),
            [
                "measure",
                "source_column",
                "date",
            ],
        ]
        .drop_duplicates()
        .to_dict("records")
    )
    excluded = (
        metadata.get("excluded_invalid_date_visits", [])
        + source.attrs.get("excluded_invalid_date_visits", [])
        + rejected
    )
    excluded = list(
        {
            (row["measure"], row["source_column"], str(row["date"])): row
            for row in excluded
        }.values()
    )
    metadata["excluded_invalid_date_visits"] = excluded
    if excluded:
        warnings.warn(
            f"Excluded {len(excluded)} assessment columns with invalid dates; "
            "see extraction_metadata.json. No replacement dates were inferred.",
            stacklevel=2,
        )
    scoped = restrict_analysis_dates(dated.dropna(subset=["date"]), "date", config)
    items = scoped.loc[~scoped["is_total"]].copy()
    for scale in SCALES:
        if items.loc[items["measure"].eq(scale), "value"].notna().sum() == 0:
            raise ValueError(
                f"{scale}: no numeric item scores remain before the cutoff."
            )
    checks = check_totals(scoped)
    problems = checks["status"].ne("matched").sum()
    if problems:
        warnings.warn(
            f"{problems} visits have incomplete items or a total mismatch; "
            "see total_score_check.csv. Source items are unchanged.",
            stacklevel=2,
        )
    end = analysis_end_date(config)
    try:
        response = clinical_response(config)
    except FileNotFoundError:
        master = find_latest_trbd_master_file(
            config["paths"]["trbd_clinical_scores_dir"]
        )
        response = clinical_response(config, parse_patient_sheet(master, patient))
    metadata.update(
        {
            "analysis_end_date": None if end is None else end.date().isoformat(),
            "response_start_day": response["response_start_day"],
            "response_definition": response,
            "total_score_overrides_applied_to_items": False,
            "same_date_visits": "retained separately in source-column order",
            "items": {
                scale: items.loc[items["measure"].eq(scale)]
                .sort_values("item_order")["item"]
                .drop_duplicates()
                .tolist()
                for scale in SCALES
            },
            "total_checks": checks["status"].value_counts().to_dict(),
        }
    )
    destination.mkdir(parents=True, exist_ok=True)
    source.to_csv(destination / "clinical_subscores_source.csv", index=False)
    items.to_csv(destination / "clinical_subscores.csv", index=False)
    checks.to_csv(destination / "total_score_check.csv", index=False)
    (destination / "extraction_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(f"[clinical subscores] Source: {metadata['workbook']}")
    print(f"[clinical subscores] Saved: {destination}")
    return items, metadata


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml", type=Path)
    parser.add_argument(
        "--workbook", type=Path, help="Override automatic PATIENT Data*.xlsx discovery."
    )
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="Reuse the saved item-level source, without raw-folder access.",
    )
    return parser


if __name__ == "__main__":
    args = argument_parser().parse_args()
    prepare_subscores(
        args.config, workbook_path=args.workbook, from_cache=args.from_cache
    )
