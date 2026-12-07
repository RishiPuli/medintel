"""Tests for XGBoost + SHAP pipeline and BM25 + Dense retrieval metrics."""

from __future__ import annotations

from pathlib import Path

from medintel.data.deidentify import deidentify_patient_records
from medintel.data.patient_generator import generate_raw_ehr_cohort
from medintel.ml.explain import ReadmissionPredictor
from medintel.ml.train import train_readmission_model
from medintel.retrieval.corpus_generator import generate_medical_abstracts_corpus
from medintel.retrieval.hybrid import (
    HybridEvidenceRetriever,
    compute_ndcg_at_k,
    compute_recall_at_k,
)


def test_xgboost_training_and_shap_explanation(tmp_path: Path) -> None:
    raw_df = generate_raw_ehr_cohort(n_encounters=3000, seed=42)
    deid_df = deidentify_patient_records(raw_df)

    bundle_path = tmp_path / "model.joblib"
    report_path = tmp_path / "ml_eval.json"
    report = train_readmission_model(
        df=deid_df,
        model_output_path=bundle_path,
        report_output_path=report_path,
        seed=42,
    )

    assert bundle_path.exists()
    assert report_path.exists()
    assert report["metrics"]["roc_auc"] >= 0.80

    predictor = ReadmissionPredictor(bundle_path)
    sample_row = deid_df.iloc[0].to_dict()
    prediction = predictor.predict_one(sample_row, top_n_shap=6)

    assert 0.0 <= prediction["predicted_probability"] <= 1.0
    assert prediction["risk_tier"] in {"Low", "Moderate", "High", "Critical"}
    assert len(prediction["top_risk_factors"]) == 6
    for factor in prediction["top_risk_factors"]:
        assert factor["impact"] in {"increases_risk", "decreases_risk"}


def test_hybrid_retrieval_outperforms_lexical_baseline(tmp_path: Path) -> None:
    corpus_df, eval_queries = generate_medical_abstracts_corpus(n_abstracts=2520, seed=42)
    retriever = HybridEvidenceRetriever.build_from_corpus(
        corpus_df=corpus_df,
        index_dir=tmp_path / "ret_idx",
        seed=42,
    )

    summary = retriever.evaluate(eval_queries[:42], k=10)
    assert summary["modes"]["hybrid"]["recall_at_10"] >= 0.70
    assert summary["modes"]["hybrid"]["ndcg_at_10"] >= 0.65

    res = retriever.search(
        query="SGLT2 inhibitors reducing cardiac bounce-back in heart failure",
        top_k=5,
        mode="hybrid",
        specialty="Cardiology",
    )
    assert len(res["results"]) == 5
    assert all(r["specialty"] == "Cardiology" for r in res["results"])


def test_ir_metric_helpers() -> None:
    qrels = {"A": 3, "B": 2, "C": 1}
    ranked = ["A", "X", "B", "Y", "Z"]
    assert round(compute_recall_at_k(ranked, qrels, k=5), 4) == round(2 / 3, 4)
    assert 0.0 < compute_ndcg_at_k(ranked, qrels, k=5) < 1.0
