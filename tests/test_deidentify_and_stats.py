"""Unit tests for HIPAA Safe Harbor de-identification and hypothesis testing."""

from __future__ import annotations

from medintel.analytics.hypothesis_testing import run_readmission_hypothesis_tests
from medintel.data.deidentify import deidentify_patient_records, verify_hipaa_compliance
from medintel.data.patient_generator import generate_raw_ehr_cohort


def test_hipaa_safe_harbor_deidentification() -> None:
    raw_df = generate_raw_ehr_cohort(n_encounters=600, seed=7)
    assert "mrn" in raw_df.columns
    assert "patient_name" in raw_df.columns
    assert "zip_code" in raw_df.columns
    assert "admission_date" in raw_df.columns

    deid_df = deidentify_patient_records(raw_df)
    audit = verify_hipaa_compliance(deid_df)

    assert audit["compliant"] is True
    assert audit["present_forbidden_columns"] == []
    assert audit["max_age"] <= 90
    assert audit["zip3_valid"] is True
    assert audit["tokens_valid"] is True
    assert "admission_year" in deid_df.columns
    assert "admission_quarter" in deid_df.columns


def test_hypothesis_testing_identifies_significant_risk_factors() -> None:
    raw_df = generate_raw_ehr_cohort(n_encounters=2500, seed=11)
    deid_df = deidentify_patient_records(raw_df)

    results = run_readmission_hypothesis_tests(deid_df, alpha=0.05)
    assert len(results) >= 15

    by_feature = {r.feature: r for r in results}
    # Core clinical drivers must be statistically significant at p < 0.05 after FDR
    for key_driver in (
        "num_prior_inpatient_visits",
        "charlson_comorbidity_index",
        "bnp_elevated",
        "follow_up_scheduled",
        "discharge_disposition",
    ):
        assert key_driver in by_feature
        assert by_feature[key_driver].significant_at_0_05 is True
        assert by_feature[key_driver].fdr_q_value < 0.05
