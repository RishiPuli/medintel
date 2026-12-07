"""Pydantic v2 request and response schemas for the MedIntel API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class PatientPredictRequest(BaseModel):
    patient_token: str = Field(default="PT-DEMO0001", description="De-identified patient token")
    age: int = Field(default=71, ge=18, le=90)
    sex: Literal["Female", "Male"] = "Male"
    race: Literal["White", "Black", "Hispanic", "Asian", "Other"] = "White"
    admission_type: Literal["Emergency", "Urgent", "Elective"] = "Emergency"
    discharge_disposition: Literal["Home", "Home_Health", "SNF", "Rehab", "AMA"] = "SNF"
    primary_diagnosis_group: Literal[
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
    ] = "Heart Failure"
    length_of_stay: int = Field(default=6, ge=1, le=90)
    num_prior_inpatient_visits: int = Field(default=2, ge=0, le=30)
    num_prior_ed_visits: int = Field(default=3, ge=0, le=40)
    num_prior_outpatient_visits: int = Field(default=4, ge=0, le=60)
    charlson_comorbidity_index: int = Field(default=5, ge=0, le=20)
    num_diagnoses: int = Field(default=9, ge=1, le=30)
    num_procedures: int = Field(default=2, ge=0, le=20)
    num_medications: int = Field(default=13, ge=1, le=50)
    medication_changes: int = Field(default=2, ge=0, le=15)
    polypharmacy_flag: int = Field(default=1, ge=0, le=1)
    hba1c_level: float = Field(default=7.8, ge=4.0, le=18.0)
    egfr: float = Field(default=34.0, ge=5.0, le=150.0)
    bnp_elevated: int = Field(default=1, ge=0, le=1)
    hemoglobin_g_dl: float = Field(default=10.2, ge=4.0, le=20.0)
    systolic_bp: int = Field(default=118, ge=60, le=240)
    insulin_prescribed: int = Field(default=0, ge=0, le=1)
    follow_up_scheduled: int = Field(default=0, ge=0, le=1)
    include_evidence: bool = Field(
        default=True,
        description="Auto-retrieve top clinical abstracts aligned to patient risk profile",
    )


class ShapFactorOut(BaseModel):
    feature: str
    feature_value: float
    shap_value: float
    impact: Literal["increases_risk", "decreases_risk"]


class EvidenceItemOut(BaseModel):
    rank: int
    pmid: str
    title: str
    specialty: str
    journal: str
    pub_year: int
    mesh_terms: str
    abstract_text: str
    hybrid_score: float
    bm25_score: float
    dense_score: float


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    patient_token: str
    predicted_probability: float
    predicted_readmission: bool
    decision_threshold: float
    risk_tier: Literal["Low", "Moderate", "High", "Critical"]
    model_version: str
    shap_base_value: float
    top_risk_factors: list[ShapFactorOut]
    recommended_evidence: list[EvidenceItemOut] = Field(default_factory=list)


class BatchPredictRequest(BaseModel):
    encounters: list[PatientPredictRequest] = Field(..., min_length=1, max_length=200)


class EvidenceSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=10, ge=1, le=50)
    mode: Literal["hybrid", "bm25", "dense"] = "hybrid"
    specialty: Optional[str] = None


class EvidenceSearchResponse(BaseModel):
    query: str
    mode: str
    specialty_filter: Optional[str]
    corpus_size: int
    latency_ms: float
    results: list[EvidenceItemOut]


class HealthResponse(BaseModel):
    status: str
    database_backend: str
    patient_encounters_count: int
    medical_abstracts_count: int
    ml_model_loaded: bool
    retrieval_index_loaded: bool


class PredictionLogOut(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: int
    patient_token: str
    primary_diagnosis_group: str
    predicted_probability: float
    predicted_readmission: bool
    risk_tier: str
    model_version: str
    top_risk_factors: list[dict[str, Any]]
    created_at: Optional[datetime] = None
