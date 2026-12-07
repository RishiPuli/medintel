"""SQLAlchemy 2.0 ORM models for MedIntel (PostgreSQL primary)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import Boolean, DateTime, Float, Integer, JSON, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for all MedIntel database tables."""


class PatientEncounter(Base):
    __tablename__ = "patient_encounters"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    encounter_id: Mapped[str] = mapped_column(String(32), unique=True, index=True, nullable=False)
    patient_token: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    zip3: Mapped[str] = mapped_column(String(3), nullable=False)
    admission_year: Mapped[int] = mapped_column(Integer, nullable=False)
    admission_quarter: Mapped[int] = mapped_column(Integer, nullable=False)
    age: Mapped[int] = mapped_column(Integer, nullable=False)
    age_capped_90plus: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    sex: Mapped[str] = mapped_column(String(16), nullable=False)
    race: Mapped[str] = mapped_column(String(24), nullable=False)
    admission_type: Mapped[str] = mapped_column(String(24), nullable=False)
    discharge_disposition: Mapped[str] = mapped_column(String(24), nullable=False)
    primary_diagnosis_group: Mapped[str] = mapped_column(String(48), index=True, nullable=False)
    length_of_stay: Mapped[int] = mapped_column(Integer, nullable=False)
    num_prior_inpatient_visits: Mapped[int] = mapped_column(Integer, nullable=False)
    num_prior_ed_visits: Mapped[int] = mapped_column(Integer, nullable=False)
    num_prior_outpatient_visits: Mapped[int] = mapped_column(Integer, nullable=False)
    charlson_comorbidity_index: Mapped[int] = mapped_column(Integer, nullable=False)
    num_diagnoses: Mapped[int] = mapped_column(Integer, nullable=False)
    num_procedures: Mapped[int] = mapped_column(Integer, nullable=False)
    num_medications: Mapped[int] = mapped_column(Integer, nullable=False)
    medication_changes: Mapped[int] = mapped_column(Integer, nullable=False)
    polypharmacy_flag: Mapped[int] = mapped_column(Integer, nullable=False)
    hba1c_level: Mapped[float] = mapped_column(Float, nullable=False)
    egfr: Mapped[float] = mapped_column(Float, nullable=False)
    bnp_elevated: Mapped[int] = mapped_column(Integer, nullable=False)
    hemoglobin_g_dl: Mapped[float] = mapped_column(Float, nullable=False)
    systolic_bp: Mapped[int] = mapped_column(Integer, nullable=False)
    insulin_prescribed: Mapped[int] = mapped_column(Integer, nullable=False)
    follow_up_scheduled: Mapped[int] = mapped_column(Integer, nullable=False)
    readmitted_30d: Mapped[int] = mapped_column(Integer, index=True, nullable=False)


class MedicalAbstract(Base):
    __tablename__ = "medical_abstracts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    pmid: Mapped[str] = mapped_column(String(32), unique=True, index=True, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    abstract_text: Mapped[str] = mapped_column(Text, nullable=False)
    specialty: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    subtopic_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    journal: Mapped[str] = mapped_column(String(128), nullable=False)
    pub_year: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    mesh_terms: Mapped[str] = mapped_column(Text, nullable=False)


class RiskFactorStatistic(Base):
    __tablename__ = "risk_factor_statistics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    feature: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    feature_type: Mapped[str] = mapped_column(String(24), nullable=False)
    test_name: Mapped[str] = mapped_column(String(64), nullable=False)
    statistic: Mapped[float] = mapped_column(Float, nullable=False)
    p_value: Mapped[float] = mapped_column(Float, nullable=False)
    fdr_q_value: Mapped[float] = mapped_column(Float, nullable=False)
    significant_at_0_05: Mapped[bool] = mapped_column(Boolean, index=True, nullable=False)
    effect_size: Mapped[float] = mapped_column(Float, nullable=False)
    effect_metric: Mapped[str] = mapped_column(String(32), nullable=False)
    readmitted_summary: Mapped[str] = mapped_column(String(128), nullable=False)
    non_readmitted_summary: Mapped[str] = mapped_column(String(128), nullable=False)
    clinical_interpretation: Mapped[str] = mapped_column(Text, nullable=False)


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    patient_token: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    primary_diagnosis_group: Mapped[str] = mapped_column(String(48), nullable=False)
    predicted_probability: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_readmission: Mapped[bool] = mapped_column(Boolean, nullable=False)
    risk_tier: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    shap_base_value: Mapped[float] = mapped_column(Float, nullable=False)
    top_risk_factors: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    input_payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class RetrievalAuditLog(Base):
    __tablename__ = "retrieval_audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    mode: Mapped[str] = mapped_column(String(16), nullable=False)
    specialty_filter: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    top_k: Mapped[int] = mapped_column(Integer, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    top_pmids: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class ModelEvaluation(Base):
    __tablename__ = "model_evaluations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    component: Mapped[str] = mapped_column(String(32), unique=True, index=True, nullable=False)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
