"""Command-line interface to build data, train models, index retrieval, seed DB, and serve API."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import pandas as pd
import uvicorn

from medintel.analytics.hypothesis_testing import (
    run_readmission_hypothesis_tests,
    save_hypothesis_report,
)
from medintel.config import Settings, get_settings
from medintel.data.patient_generator import build_deidentified_patient_dataset
from medintel.db.session import get_db_manager, seed_database_from_artifacts
from medintel.ml.train import train_readmission_model
from medintel.retrieval.corpus_generator import build_and_save_corpus
from medintel.retrieval.hybrid import HybridEvidenceRetriever


def run_full_pipeline(settings: Settings, seed_db: bool = True, force_refresh_db: bool = False) -> dict[str, Any]:
    """Execute end-to-end MedIntel data generation, ML training, retrieval indexing, and DB seeding."""
    t_start = time.perf_counter()
    settings.ensure_directories()

    patients_csv = settings.processed_data_dir / "patient_encounters.csv"
    abstracts_csv = settings.processed_data_dir / "medical_abstracts.csv"
    eval_queries_json = settings.processed_data_dir / "eval_queries.json"

    model_bundle_path = settings.models_dir / "readmission_pipeline.joblib"
    ml_report_path = settings.reports_dir / "ml_eval.json"
    hypothesis_report_path = settings.reports_dir / "hypothesis_tests.json"
    retrieval_report_path = settings.reports_dir / "retrieval_eval.json"

    print(f"[1/5] Generating {settings.n_patients:,} HIPAA de-identified patient encounters...")
    patient_df, hipaa_audit = build_deidentified_patient_dataset(
        output_path=patients_csv,
        n_encounters=settings.n_patients,
        seed=settings.random_seed,
    )

    print("[2/5] Running statistical hypothesis tests (p < 0.05 with BH-FDR)...")
    stat_results = run_readmission_hypothesis_tests(patient_df)
    hypothesis_summary = save_hypothesis_report(stat_results, hypothesis_report_path)

    print("[3/5] Training XGBoost 30-day readmission model + computing SHAP values...")
    ml_report = train_readmission_model(
        df=patient_df,
        model_output_path=model_bundle_path,
        report_output_path=ml_report_path,
        seed=settings.random_seed,
    )

    print(f"[4/5] Generating {settings.n_abstracts:,} medical abstracts & building BM25 + Dense indices...")
    corpus_df, eval_queries = build_and_save_corpus(
        corpus_csv_path=abstracts_csv,
        eval_queries_path=eval_queries_json,
        n_abstracts=settings.n_abstracts,
        seed=settings.random_seed,
    )
    retriever = HybridEvidenceRetriever.build_from_corpus(
        corpus_df=corpus_df,
        index_dir=settings.retrieval_dir,
        seed=settings.random_seed,
    )
    retrieval_report = retriever.evaluate(
        eval_queries=eval_queries,
        report_output_path=retrieval_report_path,
        k=10,
    )

    db_status: dict[str, Any] = {"seeded": False}
    if seed_db:
        print("[5/5] Seeding database tables...")
        mgr = get_db_manager(settings)
        with mgr.SessionLocal() as db:
            db_status = seed_database_from_artifacts(
                db=db,
                patients_csv=patients_csv,
                abstracts_csv=abstracts_csv,
                hypothesis_json=hypothesis_report_path,
                ml_report_json=ml_report_path,
                retrieval_report_json=retrieval_report_path,
                force_refresh=force_refresh_db,
            )
            db_status["backend"] = mgr.backend_name
            db_status["seeded"] = True

    elapsed = round(time.perf_counter() - t_start, 2)
    summary = {
        "elapsed_seconds": elapsed,
        "hipaa_audit": hipaa_audit,
        "hypothesis_testing": {
            "tested": hypothesis_summary["total_features_tested"],
            "significant_at_0_05": hypothesis_summary["significant_features_count"],
        },
        "xgboost_metrics": ml_report["metrics"],
        "retrieval_metrics": retrieval_report["modes"],
        "database": db_status,
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(prog="medintel", description="MedIntel Analytics & Retrieval CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pipe = sub.add_parser("pipeline", help="Run full data, ML, retrieval, and DB seeding pipeline")
    p_pipe.add_argument("--seed-db", action="store_true", default=True)
    p_pipe.add_argument("--no-seed-db", action="store_true", default=False)
    p_pipe.add_argument("--force-refresh-db", action="store_true", default=False)

    p_serve = sub.add_parser("serve", help="Start FastAPI server")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)

    p_eval_ret = sub.add_parser("eval-retrieval", help="Re-evaluate existing retrieval index")
    p_eval_ret.add_argument("--k", type=int, default=10)

    args = parser.parse_args()
    settings = get_settings()

    if args.command == "pipeline":
        run_full_pipeline(
            settings=settings,
            seed_db=(args.seed_db and not args.no_seed_db),
            force_refresh_db=args.force_refresh_db,
        )
    elif args.command == "serve":
        uvicorn.run(
            "medintel.api.main:app",
            host=args.host or settings.api_host,
            port=args.port or settings.api_port,
            reload=False,
        )
    elif args.command == "eval-retrieval":
        corpus_df = pd.read_csv(settings.processed_data_dir / "medical_abstracts.csv")
        eval_queries = json.loads(
            (settings.processed_data_dir / "eval_queries.json").read_text(encoding="utf-8")
        )
        retriever = HybridEvidenceRetriever.load(settings.retrieval_dir, corpus_df)
        report = retriever.evaluate(
            eval_queries=eval_queries,
            report_output_path=settings.reports_dir / "retrieval_eval.json",
            k=args.k,
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
