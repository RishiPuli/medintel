"""Shared clinical feature definitions and deterministic feature engineering."""

from __future__ import annotations

import pandas as pd

BASE_NUMERIC_FEATURES: tuple[str, ...] = (
    "age",
    "length_of_stay",
    "num_prior_inpatient_visits",
    "num_prior_ed_visits",
    "num_prior_outpatient_visits",
    "charlson_comorbidity_index",
    "num_diagnoses",
    "num_procedures",
    "num_medications",
    "medication_changes",
    "polypharmacy_flag",
    "hba1c_level",
    "egfr",
    "bnp_elevated",
    "hemoglobin_g_dl",
    "systolic_bp",
    "insulin_prescribed",
    "follow_up_scheduled",
)

ENGINEERED_NUMERIC_FEATURES: tuple[str, ...] = (
    "prior_total_visits",
    "acute_visit_ratio",
    "comorbidity_los_interaction",
    "renal_polypharmacy_risk",
    "hf_unfollowed_bnp_risk",
)

NUMERIC_FEATURES: tuple[str, ...] = BASE_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "sex",
    "race",
    "admission_type",
    "discharge_disposition",
    "primary_diagnosis_group",
)


def engineer_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add clinically meaningful interaction features without mutating caller DataFrame."""
    out = df.copy()
    out["polypharmacy_flag"] = (
        out["polypharmacy_flag"].astype(int)
        if "polypharmacy_flag" in out.columns
        else (out["num_medications"] >= 10).astype(int)
    )
    out["prior_total_visits"] = (
        out["num_prior_inpatient_visits"]
        + out["num_prior_ed_visits"]
        + out["num_prior_outpatient_visits"]
    )
    out["acute_visit_ratio"] = (
        out["num_prior_inpatient_visits"] + out["num_prior_ed_visits"]
    ) / (out["prior_total_visits"] + 1.0)
    out["comorbidity_los_interaction"] = (
        out["charlson_comorbidity_index"] * out["length_of_stay"]
    )
    out["renal_polypharmacy_risk"] = (
        (out["egfr"] < 40.0) & (out["polypharmacy_flag"] == 1)
    ).astype(int)
    out["hf_unfollowed_bnp_risk"] = (
        (out["primary_diagnosis_group"] == "Heart Failure")
        & (out["bnp_elevated"] == 1)
        & (out["follow_up_scheduled"] == 0)
    ).astype(int)
    return out
