"""Runtime inference and local SHAP explanation service for 30-day readmission."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from medintel.ml.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    engineer_clinical_features,
)


def classify_risk_tier(probability: float) -> str:
    """Map predicted 30-day readmission probability to a clinical risk tier."""
    if probability >= 0.65:
        return "Critical"
    if probability >= 0.38:
        return "High"
    if probability >= 0.18:
        return "Moderate"
    return "Low"


class ReadmissionPredictor:
    """Loads trained XGBoost + preprocessor bundle and computes predictions with SHAP."""

    def __init__(self, bundle_path: Path) -> None:
        if not bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found at {bundle_path}")
        bundle = joblib.load(bundle_path)
        self.model = bundle["model"]
        self.preprocessor = bundle["preprocessor"]
        self.feature_names: list[str] = bundle["feature_names"]
        self.metrics: dict[str, Any] = bundle["metrics"]
        self.global_shap: list[dict[str, Any]] = bundle["global_shap"]
        self.model_version: str = bundle["model_version"]
        self.explainer = shap.TreeExplainer(self.model)

    def _prepare_matrix(self, records: list[dict[str, Any]]) -> tuple[pd.DataFrame, np.ndarray]:
        df = pd.DataFrame(records)
        featured = engineer_clinical_features(df)
        cols = list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)
        X_encoded = self.preprocessor.transform(featured[cols])
        return featured, X_encoded

    def predict_batch(
        self,
        records: list[dict[str, Any]],
        top_n_shap: int = 8,
    ) -> list[dict[str, Any]]:
        """Predict 30-day readmission risk and per-encounter SHAP attributions."""
        if not records:
            return []

        featured_df, X_encoded = self._prepare_matrix(records)
        probs = self.model.predict_proba(X_encoded)[:, 1]
        shap_matrix = self.explainer.shap_values(X_encoded)
        if isinstance(shap_matrix, list):
            shap_matrix = shap_matrix[1]

        expected_val = self.explainer.expected_value
        if isinstance(expected_val, (list, np.ndarray)):
            base_val = float(np.asarray(expected_val).ravel()[-1])
        else:
            base_val = float(expected_val)

        threshold = float(self.metrics.get("optimal_threshold", 0.35))
        results: list[dict[str, Any]] = []

        for idx in range(len(records)):
            prob = float(probs[idx])
            row_shap = shap_matrix[idx]
            row_vals = X_encoded[idx]

            ranked_indices = np.argsort(np.abs(row_shap))[::-1][:top_n_shap]
            contributions = []
            for feat_idx in ranked_indices:
                s_val = float(row_shap[feat_idx])
                contributions.append(
                    {
                        "feature": self.feature_names[feat_idx],
                        "feature_value": round(float(row_vals[feat_idx]), 3),
                        "shap_value": round(s_val, 4),
                        "impact": "increases_risk" if s_val >= 0 else "decreases_risk",
                    }
                )

            results.append(
                {
                    "patient_token": featured_df.iloc[idx].get("patient_token", "PT-ANONYMOUS"),
                    "predicted_probability": round(prob, 4),
                    "predicted_readmission": bool(prob >= threshold),
                    "decision_threshold": threshold,
                    "risk_tier": classify_risk_tier(prob),
                    "model_version": self.model_version,
                    "shap_base_value": round(base_val, 4),
                    "top_risk_factors": contributions,
                }
            )

        return results

    def predict_one(self, record: dict[str, Any], top_n_shap: int = 8) -> dict[str, Any]:
        return self.predict_batch([record], top_n_shap=top_n_shap)[0]
