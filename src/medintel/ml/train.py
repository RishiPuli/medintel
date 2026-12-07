"""XGBoost 30-day hospital readmission training, evaluation, and global SHAP profiling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from medintel.ml.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    engineer_clinical_features,
)


def _find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    best_thresh = 0.5
    best_f1 = 0.0
    for thresh in np.linspace(0.15, 0.75, 61):
        score = f1_score(y_true, (y_prob >= thresh).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_thresh = float(thresh)
    return round(best_thresh, 3), round(best_f1, 4)


def _compute_global_shap(
    model: XGBClassifier,
    X_sample: np.ndarray,
    feature_names: list[str],
    max_rows: int = 1000,
) -> list[dict[str, Any]]:
    sample = X_sample[:max_rows]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_signed = shap_values.mean(axis=0)
    total = float(mean_abs.sum()) or 1.0

    rows = []
    for name, abs_val, signed_val in zip(feature_names, mean_abs, mean_signed):
        rows.append(
            {
                "feature": name,
                "mean_abs_shap": round(float(abs_val), 5),
                "relative_importance_pct": round(float(abs_val / total) * 100.0, 2),
                "mean_signed_shap": round(float(signed_val), 5),
            }
        )
    rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
    return rows


def train_readmission_model(
    df: pd.DataFrame,
    model_output_path: Path,
    report_output_path: Path | None = None,
    seed: int = 42,
    model_version: str = "xgb-readmit-v1.0",
) -> dict[str, Any]:
    """Train and evaluate XGBoost readmission model using patient-grouped stratified splits."""
    featured_df = engineer_clinical_features(df)
    target = featured_df["readmitted_30d"].to_numpy(dtype=int)
    groups = featured_df["patient_token"].astype(str).to_numpy()

    feature_cols = list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)
    X_df = featured_df[feature_cols]

    # 80/20 outer split grouped by patient_token to prevent longitudinal patient leakage
    outer_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_val_idx, test_idx = next(outer_splitter.split(X_df, target, groups))

    X_train_val = X_df.iloc[train_val_idx].reset_index(drop=True)
    y_train_val = target[train_val_idx]
    groups_train_val = groups[train_val_idx]

    X_test = X_df.iloc[test_idx].reset_index(drop=True)
    y_test = target[test_idx]

    # Inner validation split for early stopping
    inner_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + 1)
    tr_idx, val_idx = next(inner_splitter.split(X_train_val, y_train_val, groups_train_val))

    X_tr, y_tr = X_train_val.iloc[tr_idx], y_train_val[tr_idx]
    X_val, y_val = X_train_val.iloc[val_idx], y_train_val[val_idx]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(NUMERIC_FEATURES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        verbose_feature_names_out=False,
    )

    X_tr_enc = preprocessor.fit_transform(X_tr)
    X_val_enc = preprocessor.transform(X_val)
    X_test_enc = preprocessor.transform(X_test)
    feature_names = [str(f) for f in preprocessor.get_feature_names_out()]

    model = XGBClassifier(
        n_estimators=700,
        learning_rate=0.035,
        max_depth=4,
        min_child_weight=10,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.8,
        reg_lambda=2.5,
        gamma=0.2,
        objective="binary:logistic",
        eval_metric="auc",
        early_stopping_rounds=45,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(
        X_tr_enc,
        y_tr,
        eval_set=[(X_val_enc, y_val)],
        verbose=False,
    )

    y_val_prob = model.predict_proba(X_val_enc)[:, 1]
    y_test_prob = model.predict_proba(X_test_enc)[:, 1]

    opt_thresh, _ = _find_optimal_f1_threshold(y_val, y_val_prob)
    y_test_pred = (y_test_prob >= opt_thresh).astype(int)

    tp = int(((y_test == 1) & (y_test_pred == 1)).sum())
    tn = int(((y_test == 0) & (y_test_pred == 0)).sum())
    fp = int(((y_test == 0) & (y_test_pred == 1)).sum())
    fn = int(((y_test == 1) & (y_test_pred == 0)).sum())

    sensitivity = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)

    metrics = {
        "model_version": model_version,
        "train_samples": int(len(X_tr)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "positive_rate_test": round(float(y_test.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_test_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_test_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_test, y_test_prob)), 4),
        "optimal_threshold": opt_thresh,
        "f1_score": round(float(f1_score(y_test, y_test_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "best_iteration": int(getattr(model, "best_iteration", model.n_estimators)),
    }

    global_shap = _compute_global_shap(model, X_test_enc, feature_names)

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "metrics": metrics,
        "global_shap": global_shap,
        "model_version": model_version,
    }
    joblib.dump(bundle, model_output_path)

    report = {
        "metrics": metrics,
        "top_global_shap_features": global_shap[:15],
    }
    if report_output_path is not None:
        report_output_path.parent.mkdir(parents=True, exist_ok=True)
        report_output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
