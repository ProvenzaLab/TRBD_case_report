"""Extract the selected hemisphere's chronic LFP from Percept JSON exports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from figure2.data_processing.common import (
    load_config,
    misc_dir,
    patient_datalake_path,
    selected_hemisphere,
)


def load_json(path: Path) -> dict[str, Any]:
    """Read one Percept JSON export."""
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}.")

    return data


def parse_timestamp(value: object) -> pd.Timestamp:
    """Parse a timestamp as UTC, returning NaT for invalid values."""
    return pd.to_datetime(value, errors="coerce", utc=True)


def timestamp_offset(data: dict[str, Any]) -> pd.Timedelta | pd.NaT:
    """Return the session-end correction applied to device timestamps."""
    device_time = parse_timestamp(
        data.get("DeviceInformation", {}).get("Final", {}).get("DeviceDateTime")
    )
    session_end = parse_timestamp(data.get("SessionEndDate"))

    if pd.isna(device_time) or pd.isna(session_end):
        return pd.NaT

    return session_end - device_time


def lfp_entries(data: dict[str, Any], hemisphere: str) -> list[dict[str, Any]]:
    """Read only the requested hemisphere, without opposite-side fallback."""
    if hemisphere not in {"left", "right"}:
        raise ValueError("hemisphere must be 'left' or 'right'.")
    trend = (
        data.get("DiagnosticData", {})
        .get("LFPTrendLogs", {})
        .get(f"HemisphereLocationDef.{hemisphere.title()}", {})
    )

    if not isinstance(trend, dict):
        return []

    return [
        entry
        for day_entries in trend.values()
        if isinstance(day_entries, list)
        for entry in day_entries
        if isinstance(entry, dict)
    ]


def extract_file(
    path: Path, patient_id: str, hemisphere: str = "right"
) -> pd.DataFrame:
    """Extract normalized, hemisphere-labelled rows from one Percept JSON file."""
    data = load_json(path)
    entries = lfp_entries(data, hemisphere)

    if not entries:
        return pd.DataFrame()

    offset = timestamp_offset(data)
    rows: list[dict[str, Any]] = []

    for entry in entries:
        timestamp = parse_timestamp(entry.get("DateTime"))
        if pd.isna(timestamp):
            continue

        rows.append(
            {
                "patient_id": patient_id,
                "hemisphere": hemisphere,
                "timestamp": timestamp + offset if pd.notna(offset) else timestamp,
                f"lfp_{hemisphere}": entry.get("LFP"),
                f"stim_{hemisphere}": entry.get("AmplitudeInMilliAmps"),
                "source_file": str(path),
            }
        )

    return pd.DataFrame(rows)


def pull_raw_data(config_path: str | Path = "config.yaml") -> pd.DataFrame:
    """Extract and save chronic LFP records for the selected hemisphere."""
    config = load_config(config_path)
    patient_id = str(config["patient_id"])
    hemisphere = selected_hemisphere(config)
    power, stimulation = f"lfp_{hemisphere}", f"stim_{hemisphere}"

    # Export folders describe the device/export location, not necessarily the
    # recorded channel. A single JSON under LFP/R can contain both hemispheres.
    raw_dir = patient_datalake_path(config, patient_id, "LFP")
    output_dir = misc_dir(config) / "misc" / "neural"

    if not raw_dir.exists():
        raise FileNotFoundError(f"Neural directory not found: {raw_dir}")

    frames: list[pd.DataFrame] = []
    for path in sorted(raw_dir.rglob("*.json")):
        if path.name.startswith("._"):
            continue
        frame = extract_file(path, patient_id, hemisphere)
        if not frame.empty:
            frames.append(frame)

    if not frames:
        raise ValueError(f"No {hemisphere}-LFP data found under {raw_dir}")

    data = pd.concat(frames, ignore_index=True)
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce", utc=True)
    data[power] = pd.to_numeric(data[power], errors="coerce")
    data[stimulation] = pd.to_numeric(data[stimulation], errors="coerce")
    data = (
        data.dropna(subset=["timestamp", power])
        .sort_values(["timestamp", "source_file"])
        .reset_index(drop=True)
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "raw_lfp.parquet"
    data.to_parquet(output_path, index=False)
    (output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "patient_id": patient_id,
                "hemisphere": hemisphere,
                "source_directory": str(raw_dir),
                "source_files": sorted(data["source_file"].unique().tolist()),
                "n_raw_samples": len(data),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"[saved] {output_path}")
    print(f"[rows] {len(data)}")
    return data


if __name__ == "__main__":
    pull_raw_data()
