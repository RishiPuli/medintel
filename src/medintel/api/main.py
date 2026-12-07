"""FastAPI application entrypoint for MedIntel."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from medintel import __version__
from medintel.api.schemas import (
    BatchPredictRequest,
    EvidenceSearchRequest,
    EvidenceSearchResponse,
    HealthResponse,
    PatientPredictRequest,
    PredictionLogOut,
    PredictionResponse,
)
from medintel.api.services import MedIntelRuntime, get_runtime
from medintel.db.models import (
    MedicalAbstract,
    ModelEvaluation,
    PatientEncounter,
    PredictionLog,
    RetrievalAuditLog,
    RiskFactorStatistic,
)
from medintel.db.session import get_db, get_db_manager

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_db_manager()
    get_runtime()
    yield


app = FastAPI(
    title="MedIntel — Healthcare Intelligence & Predictive Analytics Platform",
    description=(
        "30-day hospital readmission prediction (XGBoost + SHAP), "
        "hypothesis-tested clinical risk factors (p < 0.05), "
        "and hybrid BM25 + dense vector evidence retrieval over 25K+ medical abstracts."
    ),
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _build_clinical_evidence_query(payload: PatientPredictRequest, shap_factors: list[dict[str, Any]]) -> str:
    dx = payload.primary_diagnosis_group
    top_positive = [f["feature"] for f in shap_factors if f["impact"] == "increases_risk"][:2]
    cues: list[str] = [dx, "30-day hospital readmission reduction"]
    if payload.bnp_elevated:
        cues.append("elevated natriuretic peptide BNP")
    if payload.egfr < 45:
        cues.append("chronic kidney disease low eGFR")
    if payload.polypharmacy_flag or payload.num_medications >= 10:
        cues.append("polypharmacy deprescribing medication reconciliation")
    if payload.discharge_disposition == "SNF":
        cues.append("skilled nursing facility transitional care")
    if not payload.follow_up_scheduled:
        cues.append("early outpatient follow-up bridge clinic")
    if payload.hba1c_level >= 8.5:
        cues.append("uncontrolled HbA1c diabetes discharge")
    cues.extend(top_positive)
    return " ".join(cues)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def dashboard_home() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>MedIntel API Running</h1><p>Visit <a href='/docs'>/docs</a>.</p>")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(
    db: Session = Depends(get_db),
    runtime: MedIntelRuntime = Depends(get_runtime),
) -> HealthResponse:
    mgr = get_db_manager()
    patient_count = db.scalar(select(func.count(PatientEncounter.id))) or 0
    abstract_count = db.scalar(select(func.count(MedicalAbstract.id))) or 0
    return HealthResponse(
        status="healthy",
        database_backend=mgr.backend_name,
        patient_encounters_count=int(patient_count),
        medical_abstracts_count=int(abstract_count),
        ml_model_loaded=runtime.predictor is not None,
        retrieval_index_loaded=runtime.retriever is not None,
    )


@app.get("/api/v1/analytics/summary", tags=["Analytics"])
def analytics_summary(
    db: Session = Depends(get_db),
    runtime: MedIntelRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    total_encounters = int(db.scalar(select(func.count(PatientEncounter.id))) or 0)
    unique_patients = int(db.scalar(select(func.count(func.distinct(PatientEncounter.patient_token)))) or 0)
    readmitted_count = int(
        db.scalar(
            select(func.count(PatientEncounter.id)).where(PatientEncounter.readmitted_30d == 1)
        )
        or 0
    )
    readmission_rate = round(readmitted_count / total_encounters, 4) if total_encounters > 0 else 0.0
    total_abstracts = int(db.scalar(select(func.count(MedicalAbstract.id))) or 0)
    logged_predictions = int(db.scalar(select(func.count(PredictionLog.id))) or 0)

    dx_rows = db.execute(
        select(
            PatientEncounter.primary_diagnosis_group,
            func.count(PatientEncounter.id),
            func.avg(PatientEncounter.readmitted_30d),
        )
        .group_by(PatientEncounter.primary_diagnosis_group)
        .order_by(desc(func.avg(PatientEncounter.readmitted_30d)))
    ).all()
    diagnosis_breakdown = [
        {
            "diagnosis": row[0],
            "encounters": int(row[1]),
            "readmission_rate": round(float(row[2] or 0.0), 4),
        }
        for row in dx_rows
    ]

    ml_eval = runtime.ml_report
    ret_eval = runtime.retrieval_report
    if not ml_eval:
        row = db.scalar(select(ModelEvaluation).where(ModelEvaluation.component == "readmission_xgboost"))
        if row:
            ml_eval = row.metrics_json
    if not ret_eval:
        row = db.scalar(select(ModelEvaluation).where(ModelEvaluation.component == "evidence_retrieval"))
        if row:
            ret_eval = row.metrics_json

    return {
        "cohort": {
            "total_encounters": total_encounters,
            "unique_deidentified_patients": unique_patients,
            "readmitted_30d_count": readmitted_count,
            "readmission_30d_rate": readmission_rate,
            "medical_abstracts_indexed": total_abstracts,
            "logged_predictions": logged_predictions,
            "diagnosis_breakdown": diagnosis_breakdown,
        },
        "ml_evaluation": ml_eval,
        "retrieval_evaluation": ret_eval,
    }


@app.get("/api/v1/analytics/risk-factors", tags=["Analytics"])
def get_risk_factors(
    significant_only: bool = Query(default=False),
    db: Session = Depends(get_db),
    runtime: MedIntelRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    stmt = select(RiskFactorStatistic)
    if significant_only:
        stmt = stmt.where(RiskFactorStatistic.significant_at_0_05.is_(True))
    stmt = stmt.order_by(RiskFactorStatistic.p_value.asc())
    rows = db.scalars(stmt).all()

    hypothesis_results = [
        {
            "feature": r.feature,
            "feature_type": r.feature_type,
            "test_name": r.test_name,
            "statistic": r.statistic,
            "p_value": r.p_value,
            "fdr_q_value": r.fdr_q_value,
            "significant_at_0_05": r.significant_at_0_05,
            "effect_size": r.effect_size,
            "effect_metric": r.effect_metric,
            "readmitted_summary": r.readmitted_summary,
            "non_readmitted_summary": r.non_readmitted_summary,
            "clinical_interpretation": r.clinical_interpretation,
        }
        for r in rows
    ]
    global_shap = runtime.predictor.global_shap[:15] if runtime.predictor else []
    return {
        "alpha": 0.05,
        "total_tested": len(hypothesis_results),
        "significant_count": sum(1 for r in hypothesis_results if r["significant_at_0_05"]),
        "hypothesis_tests": hypothesis_results,
        "global_shap_importance": global_shap,
    }


@app.get("/api/v1/patients", tags=["Patients"])
def list_patients(
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    diagnosis: Optional[str] = Query(default=None),
    readmitted_only: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    stmt = select(PatientEncounter)
    count_stmt = select(func.count(PatientEncounter.id))

    if diagnosis:
        stmt = stmt.where(PatientEncounter.primary_diagnosis_group == diagnosis)
        count_stmt = count_stmt.where(PatientEncounter.primary_diagnosis_group == diagnosis)
    if readmitted_only:
        stmt = stmt.where(PatientEncounter.readmitted_30d == 1)
        count_stmt = count_stmt.where(PatientEncounter.readmitted_30d == 1)

    total = int(db.scalar(count_stmt) or 0)
    items = db.scalars(stmt.offset(offset).limit(limit)).all()
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [
            {
                "encounter_id": p.encounter_id,
                "patient_token": p.patient_token,
                "zip3": p.zip3,
                "age": p.age,
                "sex": p.sex,
                "admission_type": p.admission_type,
                "discharge_disposition": p.discharge_disposition,
                "primary_diagnosis_group": p.primary_diagnosis_group,
                "length_of_stay": p.length_of_stay,
                "charlson_comorbidity_index": p.charlson_comorbidity_index,
                "num_prior_inpatient_visits": p.num_prior_inpatient_visits,
                "egfr": p.egfr,
                "hba1c_level": p.hba1c_level,
                "bnp_elevated": p.bnp_elevated,
                "follow_up_scheduled": p.follow_up_scheduled,
                "readmitted_30d": p.readmitted_30d,
            }
            for p in items
        ],
    }


@app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_readmission(
    payload: PatientPredictRequest,
    db: Session = Depends(get_db),
    runtime: MedIntelRuntime = Depends(get_runtime),
) -> PredictionResponse:
    if runtime.predictor is None:
        raise HTTPException(
            status_code=503,
            detail="XGBoost readmission model is not loaded. Run `medintel pipeline` first.",
        )

    record = payload.model_dump(exclude={"include_evidence"})
    result = runtime.predictor.predict_one(record, top_n_shap=8)

    evidence_items: list[dict[str, Any]] = []
    if payload.include_evidence and runtime.retriever is not None:
        ev_query = _build_clinical_evidence_query(payload, result["top_risk_factors"])
        ev_res = runtime.retriever.search(ev_query, top_k=3, mode="hybrid")
        evidence_items = ev_res["results"]

    log_entry = PredictionLog(
        patient_token=result["patient_token"],
        primary_diagnosis_group=payload.primary_diagnosis_group,
        predicted_probability=result["predicted_probability"],
        predicted_readmission=result["predicted_readmission"],
        risk_tier=result["risk_tier"],
        model_version=result["model_version"],
        shap_base_value=result["shap_base_value"],
        top_risk_factors=result["top_risk_factors"],
        input_payload=record,
    )
    db.add(log_entry)
    db.commit()

    return PredictionResponse(**result, recommended_evidence=evidence_items)


@app.post("/api/v1/predict/batch", response_model=list[PredictionResponse], tags=["Prediction"])
def predict_readmission_batch(
    payload: BatchPredictRequest,
    db: Session = Depends(get_db),
    runtime: MedIntelRuntime = Depends(get_runtime),
) -> list[PredictionResponse]:
    if runtime.predictor is None:
        raise HTTPException(status_code=503, detail="XGBoost readmission model is not loaded.")

    records = [item.model_dump(exclude={"include_evidence"}) for item in payload.encounters]
    results = runtime.predictor.predict_batch(records, top_n_shap=6)

    for req_item, res in zip(payload.encounters, results):
        db.add(
            PredictionLog(
                patient_token=res["patient_token"],
                primary_diagnosis_group=req_item.primary_diagnosis_group,
                predicted_probability=res["predicted_probability"],
                predicted_readmission=res["predicted_readmission"],
                risk_tier=res["risk_tier"],
                model_version=res["model_version"],
                shap_base_value=res["shap_base_value"],
                top_risk_factors=res["top_risk_factors"],
                input_payload=req_item.model_dump(exclude={"include_evidence"}),
            )
        )
    db.commit()
    return [PredictionResponse(**res) for res in results]


@app.get("/api/v1/predictions", response_model=list[PredictionLogOut], tags=["Prediction"])
def list_prediction_logs(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[PredictionLogOut]:
    rows = db.scalars(
        select(PredictionLog).order_by(desc(PredictionLog.id)).limit(limit)
    ).all()
    return [
        PredictionLogOut(
            id=r.id,
            patient_token=r.patient_token,
            primary_diagnosis_group=r.primary_diagnosis_group,
            predicted_probability=r.predicted_probability,
            predicted_readmission=r.predicted_readmission,
            risk_tier=r.risk_tier,
            model_version=r.model_version,
            top_risk_factors=r.top_risk_factors,
            created_at=r.created_at,
        )
        for r in rows
    ]


@app.post("/api/v1/evidence/search", response_model=EvidenceSearchResponse, tags=["Evidence Retrieval"])
def search_medical_evidence(
    payload: EvidenceSearchRequest,
    db: Session = Depends(get_db),
    runtime: MedIntelRuntime = Depends(get_runtime),
) -> EvidenceSearchResponse:
    if runtime.retriever is None:
        raise HTTPException(
            status_code=503,
            detail="Retrieval index is not loaded. Run `medintel pipeline` first.",
        )

    res = runtime.retriever.search(
        query=payload.query,
        top_k=payload.top_k,
        mode=payload.mode,
        specialty=payload.specialty,
    )

    audit = RetrievalAuditLog(
        query_text=payload.query,
        mode=payload.mode,
        specialty_filter=payload.specialty,
        top_k=payload.top_k,
        latency_ms=res["latency_ms"],
        top_pmids=[item["pmid"] for item in res["results"]],
    )
    db.add(audit)
    db.commit()

    return EvidenceSearchResponse(**res)


@app.get("/api/v1/evidence/{pmid}", tags=["Evidence Retrieval"])
def get_abstract_by_pmid(pmid: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    row = db.scalar(select(MedicalAbstract).where(MedicalAbstract.pmid == pmid))
    if row is None:
        raise HTTPException(status_code=404, detail=f"Abstract {pmid} not found.")
    return {
        "pmid": row.pmid,
        "title": row.title,
        "specialty": row.specialty,
        "subtopic_id": row.subtopic_id,
        "journal": row.journal,
        "pub_year": row.pub_year,
        "mesh_terms": row.mesh_terms,
        "abstract_text": row.abstract_text,
    }
