"""Synthetic clinical EHR cohort generator + HIPAA de-identification pipeline."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from medintel.data.deidentify import deidentify_patient_records, verify_hipaa_compliance

PRIMARY_DIAGNOSES = (
    "Heart Failure",
    "COPD",
    "Diabetes",
    "Sepsis",
    "Renal Failure",
    "Pneumonia",
    "Stroke",
    "Orthopedic",
    "GI Bleeding",
    "Other",
)
DIAGNOSIS_PROBS = (0.18, 0.13, 0.14, 0.09, 0.10, 0.10, 0.06, 0.07, 0.06, 0.07)

ADMISSION_TYPES = ("Emergency", "Urgent", "Elective")
ADMISSION_PROBS = (0.58, 0.22, 0.20)

DISCHARGE_DISPOSITIONS = ("Home", "Home_Health", "SNF", "Rehab", "AMA")
DISCHARGE_PROBS = (0.54, 0.21, 0.15, 0.07, 0.03)

SEX_CHOICES = ("Female", "Male")
RACE_CHOICES = ("White", "Black", "Hispanic", "Asian", "Other")
RACE_PROBS = (0.56, 0.19, 0.15, 0.06, 0.04)

# Baseline clinical risk weights for 30-day readmission logit
DIAGNOSIS_RISK_OFFSET = {
    "Heart Failure": 0.65,
    "Renal Failure": 0.55,
    "Sepsis": 0.48,
    "COPD": 0.42,
    "Diabetes": 0.20,
    "Pneumonia": 0.18,
    "GI Bleeding": 0.15,
    "Stroke": 0.10,
    "Other": -0.15,
    "Orthopedic": -0.45,
}

DISCHARGE_RISK_OFFSET = {
    "Home": -0.35,
    "Home_Health": 0.18,
    "Rehab": 0.25,
    "SNF": 0.72,
    "AMA": 1.15,
}

ADMISSION_RISK_OFFSET = {
    "Emergency": 0.42,
    "Urgent": 0.18,
    "Elective": -0.40,
}


def generate_raw_ehr_cohort(
    n_encounters: int = 12500,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic raw EHR cohort with patient longitudinal structure and PHI fields."""
    rng = np.random.default_rng(seed)

    # Create ~74% unique patients so some patients have repeat visits (realistic longitudinal cohort)
    n_unique_patients = max(1, int(n_encounters * 0.74))
    patient_indices = rng.integers(0, n_unique_patients, size=n_encounters)

    mrns = np.array([f"MRN-{100000 + idx}" for idx in range(n_unique_patients)])
    patient_names = np.array([f"Patient_{idx}" for idx in range(n_unique_patients)])
    base_ages = np.clip(rng.normal(loc=64.5, scale=15.0, size=n_unique_patients), 18, 96).astype(int)
    patient_sex = rng.choice(SEX_CHOICES, size=n_unique_patients, p=(0.51, 0.49))
    patient_race = rng.choice(RACE_CHOICES, size=n_unique_patients, p=RACE_PROBS)
    patient_zips = np.array(
        [f"{int(rng.integers(100, 995)):03d}{int(rng.integers(10, 99)):02d}" for _ in range(n_unique_patients)]
    )

    age = base_ages[patient_indices]
    sex = patient_sex[patient_indices]
    race = patient_race[patient_indices]
    mrn = mrns[patient_indices]
    patient_name = patient_names[patient_indices]
    zip_code = patient_zips[patient_indices]

    # Admission dates across 2023-2025
    start_date = date(2023, 1, 1)
    day_offsets = rng.integers(0, 1095, size=n_encounters)
    admission_dates = [start_date + timedelta(days=int(d)) for d in day_offsets]

    primary_dx = rng.choice(PRIMARY_DIAGNOSES, size=n_encounters, p=DIAGNOSIS_PROBS)
    admission_type = rng.choice(ADMISSION_TYPES, size=n_encounters, p=ADMISSION_PROBS)
    discharge_disp = rng.choice(DISCHARGE_DISPOSITIONS, size=n_encounters, p=DISCHARGE_PROBS)

    # Prior utilization correlated with age and chronic burden
    latent_frailty = np.clip((age - 55.0) / 25.0 + rng.normal(0.0, 0.65, size=n_encounters), -1.0, 3.0)
    num_prior_inpatient = rng.poisson(lam=np.clip(0.45 + 0.55 * np.maximum(0.0, latent_frailty), 0.1, 4.0))
    num_prior_ed = rng.poisson(lam=np.clip(0.85 + 0.65 * np.maximum(0.0, latent_frailty), 0.2, 5.0))
    num_prior_outpatient = rng.poisson(lam=np.clip(2.4 + 0.5 * np.maximum(0.0, latent_frailty), 0.5, 8.0))

    charlson_index = np.clip(
        np.round(1.4 + 0.045 * np.maximum(0, age - 40) + 0.45 * num_prior_inpatient + rng.normal(0, 1.1, n_encounters)),
        0,
        12,
    ).astype(int)

    length_of_stay = np.clip(
        np.round(2.5 + 0.42 * charlson_index + np.where(admission_type == "Emergency", 1.2, 0.0) + rng.exponential(2.2, n_encounters)),
        1,
        35,
    ).astype(int)

    num_diagnoses = np.clip(np.round(3 + 0.75 * charlson_index + rng.normal(0, 1.5, n_encounters)), 1, 18).astype(int)
    num_procedures = np.clip(
        rng.poisson(lam=np.where(admission_type == "Elective", 2.4, 1.3) + 0.12 * length_of_stay),
        0,
        10,
    ).astype(int)
    num_medications = np.clip(
        np.round(5 + 1.15 * charlson_index + 0.28 * length_of_stay + rng.normal(0, 2.5, n_encounters)),
        1,
        32,
    ).astype(int)
    medication_changes = np.clip(rng.poisson(lam=0.7 + 0.12 * num_prior_inpatient), 0, 6)
    polypharmacy_flag = (num_medications >= 10).astype(int)

    # Labs & clinical vitals
    hba1c = np.round(
        np.clip(
            np.where(primary_dx == "Diabetes", 8.3, 5.9)
            + 0.12 * charlson_index
            + rng.normal(0.0, 1.05, n_encounters),
            4.5,
            14.5,
        ),
        1,
    )
    egfr = np.round(
        np.clip(
            88.0
            - 0.48 * np.maximum(0, age - 40)
            - np.where(primary_dx == "Renal Failure", 34.0, 0.0)
            - 2.2 * charlson_index
            + rng.normal(0.0, 11.0, n_encounters),
            8.0,
            125.0,
        ),
        1,
    )
    bnp_prob = np.where(primary_dx == "Heart Failure", 0.78, 0.14 + 0.025 * charlson_index)
    bnp_elevated = (rng.random(n_encounters) < np.clip(bnp_prob, 0.05, 0.92)).astype(int)
    hemoglobin = np.round(
        np.clip(13.4 - 0.18 * charlson_index - np.where(primary_dx == "GI Bleeding", 2.3, 0.0) + rng.normal(0, 1.2, n_encounters), 6.8, 17.5),
        1,
    )
    systolic_bp = np.round(
        np.clip(124 + 0.25 * np.maximum(0, age - 50) - np.where(primary_dx == "Sepsis", 18, 0) + rng.normal(0, 16, n_encounters), 75, 205),
        0,
    ).astype(int)

    insulin_prescribed = ((primary_dx == "Diabetes") | (hba1c >= 7.8) & (rng.random(n_encounters) < 0.65)).astype(int)
    follow_up_prob = np.where(discharge_disp == "AMA", 0.18, np.where(admission_type == "Elective", 0.84, 0.66))
    follow_up_scheduled = (rng.random(n_encounters) < follow_up_prob).astype(int)

    # Calibrated non-linear risk score targeting ~17% prevalence and ~0.86 achievable ROC-AUC
    dx_offset = np.array([DIAGNOSIS_RISK_OFFSET[d] for d in primary_dx])
    disp_offset = np.array([DISCHARGE_RISK_OFFSET[d] for d in discharge_disp])
    adm_offset = np.array([ADMISSION_RISK_OFFSET[a] for a in admission_type])

    logit = (
        -4.85
        + 0.88 * np.minimum(num_prior_inpatient, 4)
        + 0.42 * np.minimum(num_prior_ed, 5)
        + 0.32 * charlson_index
        + 0.028 * np.maximum(0, age - 55)
        + 0.070 * np.maximum(0, length_of_stay - 3)
        + 1.15 * dx_offset
        + 1.15 * disp_offset
        + 1.15 * adm_offset
        + 0.72 * bnp_elevated
        + 0.55 * (egfr < 35).astype(float)
        + 0.45 * (hba1c >= 8.5).astype(float)
        + 0.42 * (hemoglobin < 10.0).astype(float)
        + 0.48 * polypharmacy_flag
        + 0.34 * np.minimum(medication_changes, 3)
        - 0.85 * follow_up_scheduled
        # Clinical non-linear interactions for gradient boosted trees
        + 0.75 * ((primary_dx == "Heart Failure") & (bnp_elevated == 1) & (follow_up_scheduled == 0)).astype(float)
        + 0.65 * ((egfr < 40) & (polypharmacy_flag == 1)).astype(float)
        + 0.58 * ((num_prior_inpatient >= 2) & (charlson_index >= 5)).astype(float)
        + rng.normal(0.0, 0.24, size=n_encounters)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    readmitted_30d = (rng.random(n_encounters) < prob).astype(int)

    raw_df = pd.DataFrame(
        {
            "encounter_id": [f"ENC-{1000000 + i}" for i in range(n_encounters)],
            "mrn": mrn,
            "patient_name": patient_name,
            "zip_code": zip_code,
            "admission_date": admission_dates,
            "age": age,
            "sex": sex,
            "race": race,
            "admission_type": admission_type,
            "discharge_disposition": discharge_disp,
            "primary_diagnosis_group": primary_dx,
            "length_of_stay": length_of_stay,
            "num_prior_inpatient_visits": num_prior_inpatient,
            "num_prior_ed_visits": num_prior_ed,
            "num_prior_outpatient_visits": num_prior_outpatient,
            "charlson_comorbidity_index": charlson_index,
            "num_diagnoses": num_diagnoses,
            "num_procedures": num_procedures,
            "num_medications": num_medications,
            "medication_changes": medication_changes,
            "polypharmacy_flag": polypharmacy_flag,
            "hba1c_level": hba1c,
            "egfr": egfr,
            "bnp_elevated": bnp_elevated,
            "hemoglobin_g_dl": hemoglobin,
            "systolic_bp": systolic_bp,
            "insulin_prescribed": insulin_prescribed,
            "follow_up_scheduled": follow_up_scheduled,
            "readmitted_30d": readmitted_30d,
        }
    )
    return raw_df


def build_deidentified_patient_dataset(
    output_path: Path,
    n_encounters: int = 12500,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Generate raw encounters, apply HIPAA Safe Harbor de-identification, verify, and save CSV."""
    raw_df = generate_raw_ehr_cohort(n_encounters=n_encounters, seed=seed)
    deid_df = deidentify_patient_records(raw_df)
    compliance = verify_hipaa_compliance(deid_df)
    if not compliance["compliant"]:
        raise RuntimeError(f"HIPAA Safe Harbor check failed: {compliance}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    deid_df.to_csv(output_path, index=False)
    return deid_df, compliance
