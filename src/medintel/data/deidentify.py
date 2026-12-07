"""HIPAA Safe Harbor de-identification utilities for patient EHR encounters."""

from __future__ import annotations

import hashlib
import hmac
from datetime import timedelta
from typing import Iterable

import pandas as pd

DIRECT_PHI_COLUMNS = (
    "patient_name",
    "mrn",
    "ssn",
    "phone",
    "email",
    "street_address",
    "dob",
)

# Standard HIPAA Safe Harbor 3-digit ZIP prefixes with population < 20,000 suppressed to "000"
LOW_POP_ZIP3_PREFIXES = frozenset(
    {
        "036", "059", "063", "102", "203", "556", "692", "790", "821",
        "823", "830", "831", "878", "879", "884", "890", "893",
    }
)


def tokenize_identifier(raw_id: str, salt: str = "medintel-hipaa-salt-2026") -> str:
    """Create a deterministic pseudonymous SHA-256 HMAC token for a raw patient identifier."""
    digest = hmac.new(
        salt.encode("utf-8"),
        str(raw_id).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"PT-{digest[:16].upper()}"


def generalize_zip3(zip_code: str) -> str:
    """Truncate 5-digit ZIP code to 3-digit Safe Harbor prefix, suppressing sparse prefixes."""
    digits = "".join(ch for ch in str(zip_code) if ch.isdigit())
    if len(digits) < 3:
        return "000"
    prefix = digits[:3]
    return "000" if prefix in LOW_POP_ZIP3_PREFIXES else prefix


def _patient_date_shift_days(patient_token: str) -> int:
    """Deterministic per-patient shift in [-180, +180] days preserving intra-patient intervals."""
    val = int(hashlib.sha256(patient_token.encode("utf-8")).hexdigest()[:8], 16)
    return (val % 361) - 180


def deidentify_patient_records(
    raw_df: pd.DataFrame,
    salt: str = "medintel-hipaa-salt-2026",
) -> pd.DataFrame:
    """Apply HIPAA Safe Harbor de-identification transformations to raw EHR encounters.

    Transformations:
      1. Replace raw `mrn` with pseudonymous HMAC-SHA256 `patient_token`.
      2. Drop all direct PHI columns (`patient_name`, `mrn`, `ssn`, `phone`, `email`, `street_address`, `dob`).
      3. Cap ages > 89 at 90 and flag `age_capped_90plus`.
      4. Truncate 5-digit `zip_code` to Safe Harbor `zip3`.
      5. Shift `admission_date` by a consistent per-patient offset and store `admission_year` / `admission_quarter`.
    """
    df = raw_df.copy()

    if "mrn" not in df.columns:
        raise ValueError("Input DataFrame must contain 'mrn' column for tokenization.")

    df["patient_token"] = df["mrn"].map(lambda val: tokenize_identifier(val, salt=salt))

    if "zip_code" in df.columns:
        df["zip3"] = df["zip_code"].map(generalize_zip3)
        df = df.drop(columns=["zip_code"])

    if "age" in df.columns:
        df["age_capped_90plus"] = df["age"] > 89
        df["age"] = df["age"].clip(upper=90).astype(int)

    if "admission_date" in df.columns:
        admit_dt = pd.to_datetime(df["admission_date"])
        shifts = df["patient_token"].map(_patient_date_shift_days)
        shifted_dt = [dt + timedelta(days=int(d)) for dt, d in zip(admit_dt, shifts)]
        shifted_series = pd.Series(shifted_dt, index=df.index)
        df["admission_year"] = shifted_series.dt.year.astype(int)
        df["admission_quarter"] = shifted_series.dt.quarter.astype(int)
        df = df.drop(columns=["admission_date"])

    cols_to_drop = [col for col in DIRECT_PHI_COLUMNS if col in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    return df


def verify_hipaa_compliance(
    df: pd.DataFrame,
    forbidden_columns: Iterable[str] = DIRECT_PHI_COLUMNS + ("zip_code", "admission_date"),
) -> dict[str, object]:
    """Verify that a DataFrame passes HIPAA Safe Harbor structural checks."""
    present_forbidden = [c for c in forbidden_columns if c in df.columns]
    max_age = int(df["age"].max()) if "age" in df.columns and len(df) > 0 else 0
    zip3_valid = (
        bool(df["zip3"].astype(str).str.fullmatch(r"\d{3}").all())
        if "zip3" in df.columns and len(df) > 0
        else True
    )
    tokens_valid = (
        bool(df["patient_token"].astype(str).str.startswith("PT-").all())
        if "patient_token" in df.columns and len(df) > 0
        else False
    )

    compliant = (
        len(present_forbidden) == 0
        and max_age <= 90
        and zip3_valid
        and tokens_valid
    )
    return {
        "compliant": compliant,
        "present_forbidden_columns": present_forbidden,
        "max_age": max_age,
        "zip3_valid": zip3_valid,
        "tokens_valid": tokens_valid,
        "record_count": int(len(df)),
        "unique_patient_tokens": int(df["patient_token"].nunique()) if "patient_token" in df.columns else 0,
    }
