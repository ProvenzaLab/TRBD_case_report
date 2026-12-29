"""Shared, deterministic study metadata loaders."""

from __future__ import annotations

import json
import os
import re
from datetime import date
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import yaml

from figure2.data_processing.clinical.corrections import apply_clinical_score_overrides
from figure2.data_processing.clinical.response import derive_response

IMPLANT_VISIT = "Implantation"
DBS_VISIT = "DBS Activation"


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Read the local YAML configuration without importing processing stages."""
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("config.yaml must contain a YAML mapping.")
    return config


def analysis_end_date(config: dict) -> pd.Timestamp | None:
    """Optional inclusive last local date; never inferred from observed outcomes."""
    value = config.get("analysis_end_date")
    if value is None:
        return None
    if not isinstance(value, (str, date)) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}", str(value)
    ):
        raise ValueError("analysis_end_date must be a date in YYYY-MM-DD format.")
    try:
        return pd.Timestamp(value).normalize()
    except ValueError as error:
        raise ValueError("analysis_end_date must be a valid date.") from error


def restrict_analysis_dates(
    frame: pd.DataFrame, column: str, config: dict, *, utc: bool = False
) -> pd.DataFrame:
    """Keep dates through the configured local endpoint, without changing input."""
    end = analysis_end_date(config)
    if end is None:
        return frame.copy()
    values = pd.to_datetime(frame[column], errors="coerce", utc=utc)
    if values.dt.tz is not None:
        values = values.dt.tz_convert(local_timezone(config)).dt.tz_localize(None)
    return frame.loc[values.dt.normalize().le(end)].copy()


def analysis_scope_metadata(config: dict) -> dict:
    """Save private cutoff and correction settings with every analysis."""
    end = analysis_end_date(config)
    return {
        "end_date": None if end is None else end.date().isoformat(),
        "end_date_inclusive": True,
        "clinical_score_overrides": json.loads(
            json.dumps(config.get("clinical_score_overrides", []), default=str)
        ),
    }


def validate_analysis_scope(metadata: dict, config: dict) -> None:
    """Refuse saved significance values from a different cutoff or correction."""
    expected = analysis_scope_metadata(config)
    saved = metadata.get("analysis_scope", analysis_scope_metadata({}))
    if saved != expected:
        raise ValueError(
            "Saved analysis cutoff or clinical corrections are outdated; "
            "rerun associations for both hemispheres before plotting/correcting."
        )


def clinical_response(config: dict, clinical: pd.DataFrame | None = None) -> dict:
    """Derive response from corrected, in-scope clinical totals, never config dates."""
    if clinical is None:
        clinical = pd.read_csv(clinical_scores_path(config))
    clinical, _ = apply_clinical_score_overrides(clinical, config)
    clinical = restrict_analysis_dates(clinical, "date", config)
    dbs_on, implantation = load_key_dates(clinical, str(config["patient_id"]))
    return derive_response(clinical, str(config["patient_id"]), dbs_on, implantation)


def response_start_day(config: dict) -> int:
    return clinical_response(config)["response_start_day"]


def validate_response_definition(metadata: dict, config: dict) -> None:
    """Reject phase estimates from a different baseline, rule or confirmation."""
    phase = metadata.get("pre_post_comparison", {})
    expected = clinical_response(config)
    if (
        phase.get("response_definition") != expected
        or phase.get("response_start_day") != expected["response_start_day"]
    ):
        raise ValueError("Saved response boundary is outdated; rerun associations.")


def selected_hemisphere(config: dict) -> str:
    """Resolve the CLI override or configured hemisphere (right by default)."""
    hemisphere = os.environ.get("FIGURE2_HEMISPHERE", config.get("hemisphere", "right"))
    if hemisphere not in {"left", "right"}:
        raise ValueError("hemisphere must be 'left' or 'right'.")
    return hemisphere


def datalake_project_root(config: dict) -> Path:
    """Return the configured project root shared by all datalake modalities."""
    value = config.get("paths", {}).get("datalake_project_root")
    if not value:
        raise KeyError("config.yaml is missing paths.datalake_project_root")
    return Path(value).expanduser()


def patient_datalake_path(
    config: dict,
    patient_id: str,
    *parts: str,
) -> Path:
    """Build a patient-specific path beneath the configured datalake root."""
    return datalake_project_root(config).joinpath(str(patient_id), *parts)


def misc_dir(config: dict) -> Path:
    """Return the selected hemisphere's results root, never the shared base."""
    base = Path(config.get("paths", {}).get("results_dir", "results")).expanduser()
    return base / selected_hemisphere(config)


def clinical_scores_path(config: dict) -> Path:
    return misc_dir(config) / "misc" / "clinical" / "clinical_scores.csv"


def load_study_dates(
    config: dict, patient_id: str
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Load exact implantation and DBS-activation dates from visit rows."""
    path = clinical_scores_path(config)
    if not path.exists():
        raise FileNotFoundError(
            f"Clinical table not found: {path}\n"
            "Run the clinical processing stage first."
        )

    dbs_on, implantation = load_key_dates(pd.read_csv(path), patient_id)
    return implantation, dbs_on


def load_key_dates(
    clinical: pd.DataFrame, patient_id: str
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return exact DBS-activation and implantation dates from clinical rows."""
    required = {"patient_id", "date", "visit_name"}
    missing = required - set(clinical.columns)
    if missing:
        raise ValueError(f"Clinical table is missing: {sorted(missing)}")

    clinical = clinical.loc[:, ["patient_id", "date", "visit_name"]].copy()
    clinical["patient_id"] = clinical["patient_id"].astype(str)
    clinical["date"] = pd.to_datetime(clinical["date"], errors="coerce").dt.normalize()
    clinical["visit_name"] = clinical["visit_name"].astype("string").str.strip()
    clinical = clinical[clinical["patient_id"].eq(str(patient_id))]

    def exact_date(visit_name: str) -> pd.Timestamp:
        dates = (
            clinical.loc[clinical["visit_name"].eq(visit_name), "date"]
            .dropna()
            .drop_duplicates()
        )
        if len(dates) != 1:
            raise ValueError(
                f"Expected exactly one {visit_name!r} date for {patient_id}; "
                f"found {len(dates)}."
            )
        return pd.Timestamp(dates.iloc[0]).normalize()

    return exact_date(DBS_VISIT), exact_date(IMPLANT_VISIT)


def local_timezone(config: dict) -> ZoneInfo:
    """Require the configured home timezone, including daylight-saving changes."""
    name = config.get("timezone")
    if not name:
        raise ValueError("Set timezone to the patient's home IANA timezone.")
    try:
        return ZoneInfo(str(name))
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown home timezone: {name!r}") from exc
