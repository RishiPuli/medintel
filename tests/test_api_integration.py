"""End-to-end API route, schema, ML/SHAP, retrieval, and database integration tests."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine

from medintel.analytics.hypothesis_testing import (
    run_readmission_hypothesis_tests,
    save_hypothesis_report,
)
from medintel.api.main import (
    analytics_summary,
    get_abstract_by_pmid,
    get_risk_factors,
    health_check,
    list_patients,
    list_prediction_logs,
    predict_readmission,
    predict_readmission_batch,
    search_medical_evidence,
)
from medintel.api.schemas import (
    BatchPredictRequest,
    EvidenceSearchRequest,
    PatientPredictRequest,
)
from medintel.api.services import MedIntelRuntime, reset_runtime
from medintel.config import Settings
from medintel.data.patient_generator import build_deidentified_patient_dataset
from medintel.db.session import reset_db_manager, seed_database_from_artifacts
from medintel.ml.explain import ReadmissionPredictor
from medintel.ml.train import train_readmission_model
from medintel.retrieval.corpus_generator import build_and_save_corpus
from medintel.retrieval.hybrid import HybridEvidenceRetriever


def test_fastapi_end_to_end(tmp_path: Path) -> None:
    patients_csv = tmp_path / "patients.csv"
    abstracts_csv = tmp_path / "abstracts.csv"
    eval_json = tmp_path / "eval_queries.json"
    hyp_json = tmp_path / "hypothesis.json"
    ml_json = tmp_path / "ml_eval.json"
    ret_json = tmp_path / "ret_eval.json"
    model_path = tmp_path / "readmission.joblib"
    ret_dir = tmp_path / "retrieval_idx"

    patient_df, _ = build_deidentified_patient_dataset(patients_csv, n_encounters=1200, seed=42)
    stat_results = run_readmission_hypothesis_tests(patient_df)
    save_hypothesis_report(stat_results, hyp_json)
    ml_report = train_readmission_model(patient_df, model_path, ml_json, seed=42)

    corpus_df, eval_queries = build_and_save_corpus(
        abstracts_csv, eval_json, n_abstracts=1400, seed=42
    )
    retriever = HybridEvidenceRetriever.build_from_corpus(corpus_df, ret_dir, seed=42)
    ret_report = retriever.evaluate(eval_queries[:28], ret_json, k=10)

    db_file = tmp_path / "test_medintel.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False}
    )
    mgr = reset_db_manager(engine=engine, backend_name="sqlite-test")
    with mgr.SessionLocal() as db:
        seed_database_from_artifacts(
            db=db,
            patients_csv=patients_csv,
            abstracts_csv=abstracts_csv,
            hypothesis_json=hyp_json,
            ml_report_json=ml_json,
            retrieval_report_json=ret_json,
        )

    runtime = MedIntelRuntime(Settings())
    runtime.predictor = ReadmissionPredictor(model_path)
    runtime.retriever = retriever
    runtime.ml_report = ml_report
    runtime.retrieval_report = ret_report
    reset_runtime(runtime)

    with mgr.SessionLocal() as db:
        h_data = health_check(db=db, runtime=runtime)
        assert h_data.status == "healthy"
        assert h_data.patient_encounters_count == 1200
        assert h_data.medical_abstracts_count == 1400
        assert h_data.ml_model_loaded is True
        assert h_data.retrieval_index_loaded is True

        summary = analytics_summary(db=db, runtime=runtime)
        assert summary["cohort"]["total_encounters"] == 1200
        assert summary["ml_evaluation"]["metrics"]["roc_auc"] >= 0.80

        rf = get_risk_factors(significant_only=True, db=db, runtime=runtime)
        assert rf["significant_count"] > 0
        assert len(rf["global_shap_importance"]) > 0

        patients_page = list_patients(
            limit=10, offset=0, diagnosis=None, readmitted_only=False, db=db
        )
        assert patients_page["total"] == 1200
        assert len(patients_page["items"]) == 10

        pred_req = PatientPredictRequest(
            patient_token="PT-TEST001",
            age=76,
            primary_diagnosis_group="Heart Failure",
            discharge_disposition="SNF",
            num_prior_inpatient_visits=3,
            bnp_elevated=1,
            follow_up_scheduled=0,
            include_evidence=True,
        )
        p_data = predict_readmission(payload=pred_req, db=db, runtime=runtime)
        assert 0.0 <= p_data.predicted_probability <= 1.0
        assert len(p_data.top_risk_factors) == 8
        assert len(p_data.recommended_evidence) == 3

        batch_res = predict_readmission_batch(
            payload=BatchPredictRequest(encounters=[pred_req]),
            db=db,
            runtime=runtime,
        )
        assert len(batch_res) == 1

        ev_data = search_medical_evidence(
            payload=EvidenceSearchRequest(
                query="kidney dysfunction low eGFR finerenone outcomes",
                top_k=5,
                mode="hybrid",
            ),
            db=db,
            runtime=runtime,
        )
        assert len(ev_data.results) == 5

        first_pmid = ev_data.results[0].pmid
        pmid_doc = get_abstract_by_pmid(pmid=first_pmid, db=db)
        assert pmid_doc["pmid"] == first_pmid

        logs = list_prediction_logs(limit=20, db=db)
        assert len(logs) >= 2
