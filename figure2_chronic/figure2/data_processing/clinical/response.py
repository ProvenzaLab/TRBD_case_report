"""Deterministic MADRS response onset, independent of neural measurements."""

from __future__ import annotations

import numpy as np
import pandas as pd

RESPONSE_RULE = "madrs_ge50_presurgical_two_consecutive_assessments_v2"


def derive_response(
    clinical: pd.DataFrame,
    patient_id: str,
    dbs_on: pd.Timestamp,
    implantation: pd.Timestamp,
) -> dict:
    """Date onset to the first of two consecutive ≥50% MADRS reductions.

    Baseline is the latest valid date strictly before implantation. Same-day
    totals are averaged, so duplicate ratings cannot confirm sustained response.
    Missing scores are not imputed. Confirmation uses the next valid MADRS
    assessment, not a fixed duration or inferred daily symptom states.
    """
    required = {"patient_id", "date", "measure", "value"}
    if missing := required - set(clinical.columns):
        raise ValueError(
            f"Response calculation needs clinical columns: {sorted(missing)}"
        )
    measure = clinical["measure"].astype("string").str.lower()
    selected = clinical.loc[
        clinical["patient_id"].astype(str).eq(str(patient_id))
        & (measure.eq("madrs") | measure.str.contains(r"montgomery.*asberg", na=False))
    ].copy()
    selected["date"] = pd.to_datetime(selected["date"], errors="coerce").dt.normalize()
    selected["value"] = pd.to_numeric(selected["value"], errors="coerce")
    selected = selected.dropna(subset=["date", "value"])
    if (~np.isfinite(selected.value) | ~selected.value.between(0, 60)).any():
        raise ValueError("MADRS response calculation requires scores between 0 and 60.")
    scores = selected.groupby("date")["value"].mean().sort_index()
    baseline = scores.loc[scores.index < implantation]
    if baseline.empty or baseline.iloc[-1] <= 0:
        raise ValueError(
            "Sustained response requires a positive presurgical MADRS baseline."
        )
    baseline_score = float(baseline.iloc[-1])
    post = scores.loc[scores.index >= dbs_on]
    qualifying = post.le(baseline_score * 0.5)
    starts = qualifying & qualifying.shift(-1, fill_value=False)
    if not starts.any():
        raise ValueError(
            "No sustained response: need ≥50% MADRS reduction at two consecutive "
            "assessment dates within the analysis period."
        )
    onset = pd.Timestamp(starts.loc[starts].index[0])
    confirmation = pd.Timestamp(post.index[post.index.get_loc(onset) + 1])
    return {
        "rule": RESPONSE_RULE,
        "baseline_date": baseline.index[-1].date().isoformat(),
        "baseline_madrs": baseline_score,
        "reduction_threshold": 0.5,
        "threshold_is_strict": False,
        "baseline_reference": "latest_valid_pre_implantation_assessment",
        "confirmation_assessments": 2,
        "response_start_date": onset.date().isoformat(),
        "response_start_day": int((onset - dbs_on).days),
        "onset_madrs": float(post.loc[onset]),
        "confirmation_date": confirmation.date().isoformat(),
        "confirmation_madrs": float(post.loc[confirmation]),
    }
