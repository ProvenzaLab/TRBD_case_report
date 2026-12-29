"""Load raw Oura JSON records for one patient."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from figure2.data_processing.common import load_config, patient_datalake_path

DAILY_ENDPOINTS = {
    "daily_activity",
    "daily_sleep",
    "daily_spo2",
    "sleep",
}


def load_json(path: str | Path) -> Any:
    """Load one JSON file."""
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_records(data: Any) -> list[dict[str, Any]]:
    """Normalize an Oura payload to a list of dictionaries."""
    if isinstance(data, list):
        return [record for record in data if isinstance(record, dict)]

    if isinstance(data, dict):
        nested = data.get("data")

        if isinstance(nested, list):
            return [record for record in nested if isinstance(record, dict)]

        return [data]

    return []


def infer_endpoint(path: Path) -> str | None:
    """Infer the Oura endpoint from the file path."""
    path_parts = {part.lower() for part in path.parts}

    for endpoint in DAILY_ENDPOINTS:
        if endpoint.lower() in path_parts:
            return endpoint

    # Fallback for filenames such as daily_activity_{{PRIVATE_VALUE_014}}.json.
    filename = path.stem.lower()

    for endpoint in DAILY_ENDPOINTS:
        if endpoint.lower() in filename:
            return endpoint

    return None


def find_oura_json_files(
    raw_dir: str | Path,
) -> list[tuple[Path, str]]:
    """Find supported Oura JSON files recursively."""
    raw_dir = Path(raw_dir).expanduser()

    if not raw_dir.exists():
        raise FileNotFoundError(f"Oura raw-data directory not found: {raw_dir}")

    files: list[tuple[Path, str]] = []

    for path in raw_dir.rglob("*.json"):
        endpoint = infer_endpoint(path)

        if endpoint is not None:
            files.append((path, endpoint))

    return sorted(files)


def pull_raw_oura_data(
    config_path: str | Path = "config.yaml",
) -> dict[str, list[tuple[Path, dict[str, Any]]]]:
    """
    Load raw Oura records grouped by endpoint.

    Returns
    -------
    dict
        Keys are endpoint names. Values are lists of
        ``(source_path, record)`` tuples.
    """
    config = load_config(config_path)

    patient_id = str(config["patient_id"])
    raw_dir = patient_datalake_path(config, patient_id, "oura")

    grouped: dict[str, list[tuple[Path, dict[str, Any]]]] = {}

    for source_path, endpoint in find_oura_json_files(raw_dir):
        data = load_json(source_path)

        for record in normalize_records(data):
            grouped.setdefault(endpoint, []).append((source_path, record))

    if not grouped:
        raise ValueError(
            f"No supported Oura JSON records found for {patient_id} under {raw_dir}."
        )

    print(f"[Oura] Patient: {patient_id}")
    print(f"[Oura] Raw directory: {raw_dir}")

    for endpoint, records in sorted(grouped.items()):
        print(f"[Oura] {endpoint}: {len(records)} records")

    return grouped
