"""Explicit, audited clinical-team corrections; source records stay unchanged."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd


def apply_clinical_score_overrides(
    clinical: pd.DataFrame, config: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replace a patient/date/scale with one documented adjudicated score."""
    out = clinical.copy()
    audit = []
    corrections = config.get("clinical_score_overrides", [])
    if not isinstance(corrections, list):
        raise ValueError("clinical_score_overrides must be a list.")
    if not corrections:
        return out, pd.DataFrame(
            columns=[
                "patient_id",
                "date",
                "measure",
                "original_values",
                "value",
                "reason",
            ]
        )
    patient = str(config["patient_id"])
    measure = out["measure"].astype("string").str.lower()
    scales = pd.Series(pd.NA, index=out.index, dtype="string")
    scales.loc[measure.eq("ymrs") | measure.str.contains(r"young.*mania", na=False)] = (
        "YMRS"
    )
    scales.loc[
        measure.eq("madrs") | measure.str.contains(r"montgomery.*asberg", na=False)
    ] = "MADRS"
    dates = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    seen = set()
    for entry in corrections:
        if not isinstance(entry, dict):
            raise ValueError("Each clinical correction must be a mapping.")
        scale = str(entry.get("measure", "")).upper()
        date_text = str(entry.get("date", ""))
        reason = str(entry.get("reason", "")).strip()
        value = entry.get("value")
        if (
            scale not in {"MADRS", "YMRS"}
            or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_text)
            or not reason
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not 0 <= value <= 60
        ):
            raise ValueError(
                "Clinical corrections need a valid date, scale, score and reason."
            )
        date_value = pd.Timestamp(date_text)
        key = (date_text, scale)
        if key in seen:
            raise ValueError(
                "Duplicate clinical correction for the same date and scale."
            )
        seen.add(key)
        mask = (
            out["patient_id"].astype(str).eq(patient)
            & dates.eq(date_value)
            & scales.eq(scale)
        )
        matches = out.index[mask]
        if not len(matches):
            raise ValueError(
                f"Clinical correction has no matching {scale} observation "
                f"on {date_text}."
            )
        original = pd.to_numeric(out.loc[matches, "value"], errors="coerce")
        audit.append(
            {
                "patient_id": patient,
                "date": date_text,
                "measure": scale,
                "original_values": json.dumps(original.tolist()),
                "value": float(value),
                "reason": reason,
            }
        )
        out.loc[matches[0], "value"] = float(value)
        # Multiple source ratings become one clinical-team adjudicated score,
        # never their arithmetic mean or duplicate plotted points.
        out = out.drop(index=matches[1:])
        scales = scales.loc[out.index]
        dates = dates.loc[out.index]
    return out.reset_index(drop=True), pd.DataFrame(audit)
