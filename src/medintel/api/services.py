"""Application runtime service registry for ML predictor and hybrid retriever."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from medintel.config import Settings, get_settings
from medintel.ml.explain import ReadmissionPredictor
from medintel.retrieval.hybrid import HybridEvidenceRetriever


class MedIntelRuntime:
    """Holds loaded ML model bundle, retrieval indices, and evaluation reports."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.predictor: ReadmissionPredictor | None = None
        self.retriever: HybridEvidenceRetriever | None = None
        self.ml_report: dict[str, Any] = {}
        self.retrieval_report: dict[str, Any] = {}
        self.hypothesis_report: dict[str, Any] = {}

    def load_artifacts(self) -> None:
        model_path = self.settings.models_dir / "readmission_pipeline.joblib"
        if model_path.exists():
            self.predictor = ReadmissionPredictor(model_path)

        corpus_csv = self.settings.processed_data_dir / "medical_abstracts.csv"
        bm25_meta = self.settings.retrieval_dir / "bm25_meta.joblib"
        dense_meta = self.settings.retrieval_dir / "dense_meta.joblib"
        if corpus_csv.exists() and bm25_meta.exists() and dense_meta.exists():
            corpus_df = pd.read_csv(corpus_csv)
            self.retriever = HybridEvidenceRetriever.load(
                self.settings.retrieval_dir, corpus_df
            )

        self.ml_report = self._load_json(self.settings.reports_dir / "ml_eval.json")
        self.retrieval_report = self._load_json(self.settings.reports_dir / "retrieval_eval.json")
        self.hypothesis_report = self._load_json(self.settings.reports_dir / "hypothesis_tests.json")

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}


_RUNTIME: MedIntelRuntime | None = None


def get_runtime() -> MedIntelRuntime:
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = MedIntelRuntime()
        _RUNTIME.load_artifacts()
    return _RUNTIME


def reset_runtime(runtime: MedIntelRuntime | None = None) -> MedIntelRuntime:
    global _RUNTIME
    if runtime is not None:
        _RUNTIME = runtime
        return _RUNTIME
    _RUNTIME = MedIntelRuntime()
    _RUNTIME.load_artifacts()
    return _RUNTIME
