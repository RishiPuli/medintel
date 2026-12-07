"""Statistical hypothesis testing (p < 0.05 with BH-FDR) for 30-day readmission risk factors."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

CONTINUOUS_FEATURES: tuple[str, ...] = (
    "age",
    "length_of_stay",
    "num_prior_inpatient_visits",
    "num_prior_ed_visits",
    "num_prior_outpatient_visits",
    "charlson_comorbidity_index",
    "num_diagnoses",
    "num_procedures",
    "num_medications",
    "medication_changes",
    "hba1c_level",
    "egfr",
    "hemoglobin_g_dl",
    "systolic_bp",
)

BINARY_OR_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "polypharmacy_flag",
    "bnp_elevated",
    "insulin_prescribed",
    "follow_up_scheduled",
    "admission_type",
    "discharge_disposition",
    "primary_diagnosis_group",
    "sex",
    "race",
)


@dataclass
class RiskFactorTestResult:
    """Result of a hypothesis test comparing readmitted vs. non-readmitted encounters."""

    feature: str
    feature_type: str
    test_name: str
    statistic: float
    p_value: float
    fdr_q_value: float
    significant_at_0_05: bool
    effect_size: float
    effect_metric: str
    readmitted_summary: str
    non_readmitted_summary: str
    clinical_interpretation: str


def _benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR adjusted q-values."""
    n = len(p_values)
    if n == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    q_vals = [1.0] * n
    running_min = 1.0
    for rank_idx in range(n - 1, -1, -1):
        orig_idx, p_val = indexed[rank_idx]
        rank = rank_idx + 1
        candidate = (p_val * n) / rank
        running_min = min(running_min, candidate)
        q_vals[orig_idx] = float(min(1.0, running_min))
    return q_vals


def _cohens_d(group1: np.ndarray, group0: np.ndarray) -> float:
    n1, n0 = len(group1), len(group0)
    if n1 < 2 or n0 < 2:
        return 0.0
    var1 = np.var(group1, ddof=1)
    var0 = np.var(group0, ddof=1)
    pooled_sd = np.sqrt(((n1 - 1) * var1 + (n0 - 1) * var0) / max(1, (n1 + n0 - 2)))
    if pooled_sd == 0:
        return 0.0
    return float((np.mean(group1) - np.mean(group0)) / pooled_sd)


def _cramers_v(chi2_stat: float, table: np.ndarray) -> float:
    n = table.sum()
    if n == 0:
        return 0.0
    r, k = table.shape
    denom = max(1, min(r - 1, k - 1))
    return float(np.sqrt(chi2_stat / (n * denom)))


def _binary_odds_ratio(g1: pd.Series, g0: pd.Series) -> float:
    a = float((g1 == 1).sum()) + 0.5
    b = float((g1 == 0).sum()) + 0.5
    c = float((g0 == 1).sum()) + 0.5
    d = float((g0 == 0).sum()) + 0.5
    return float((a * d) / (b * c))


def run_readmission_hypothesis_tests(
    df: pd.DataFrame,
    target_col: str = "readmitted_30d",
    alpha: float = 0.05,
) -> list[RiskFactorTestResult]:
    """Run Welch's t-test / Mann-Whitney U and Chi-square tests with BH-FDR correction."""
    pos_df = df[df[target_col] == 1]
    neg_df = df[df[target_col] == 0]

    raw_results: list[dict[str, object]] = []

    for col in CONTINUOUS_FEATURES:
        if col not in df.columns:
            continue
        x1 = pos_df[col].dropna().to_numpy(dtype=float)
        x0 = neg_df[col].dropna().to_numpy(dtype=float)
        t_stat, p_val = stats.ttest_ind(x1, x0, equal_var=False)
        _, mw_p = stats.mannwhitneyu(x1, x0, alternative="two-sided")
        # Use conservative max of parametric and non-parametric p-value for robustness
        robust_p = float(max(p_val, mw_p))
        d_val = _cohens_d(x1, x0)
        mean1, sd1 = float(np.mean(x1)), float(np.std(x1, ddof=1))
        mean0, sd0 = float(np.mean(x0)), float(np.std(x0, ddof=1))

        direction = "higher" if mean1 > mean0 else "lower"
        interp = (
            f"Readmitted patients show {direction} {col} "
            f"({mean1:.2f} vs {mean0:.2f}, Cohen's d={d_val:+.2f})."
        )
        raw_results.append(
            {
                "feature": col,
                "feature_type": "continuous",
                "test_name": "Welch t-test & Mann-Whitney U",
                "statistic": float(t_stat),
                "p_value": robust_p,
                "effect_size": float(abs(d_val)),
                "effect_metric": "Cohen's d",
                "readmitted_summary": f"mean={mean1:.2f} (sd={sd1:.2f})",
                "non_readmitted_summary": f"mean={mean0:.2f} (sd={sd0:.2f})",
                "clinical_interpretation": interp,
            }
        )

    for col in BINARY_OR_CATEGORICAL_FEATURES:
        if col not in df.columns:
            continue
        contingency = pd.crosstab(df[col], df[target_col])
        if contingency.shape[0] < 2 or contingency.shape[1] < 2:
            continue
        chi2_stat, p_val, _, _ = stats.chi2_contingency(contingency)
        cramers = _cramers_v(float(chi2_stat), contingency.to_numpy())

        unique_vals = set(df[col].dropna().unique().tolist())
        if unique_vals.issubset({0, 1}):
            rate1 = float((pos_df[col] == 1).mean())
            rate0 = float((neg_df[col] == 1).mean())
            odds_r = _binary_odds_ratio(pos_df[col], neg_df[col])
            readmit_sum = f"{rate1 * 100:.1f}% positive (OR={odds_r:.2f})"
            non_readmit_sum = f"{rate0 * 100:.1f}% positive"
            interp = (
                f"Binary factor {col} has OR={odds_r:.2f} for 30-day readmission "
                f"({rate1 * 100:.1f}% vs {rate0 * 100:.1f}%)."
            )
            effect_val = float(odds_r)
            effect_metric = "Odds Ratio"
        else:
            rates = df.groupby(col)[target_col].mean().sort_values(ascending=False)
            top_cat, top_rate = rates.index[0], float(rates.iloc[0])
            low_cat, low_rate = rates.index[-1], float(rates.iloc[-1])
            readmit_sum = f"highest={top_cat} ({top_rate * 100:.1f}%)"
            non_readmit_sum = f"lowest={low_cat} ({low_rate * 100:.1f}%)"
            interp = (
                f"Category {col} strongly stratifies risk: {top_cat} ({top_rate * 100:.1f}%) "
                f"vs {low_cat} ({low_rate * 100:.1f}%)."
            )
            effect_val = float(cramers)
            effect_metric = "Cramer's V"

        raw_results.append(
            {
                "feature": col,
                "feature_type": "categorical",
                "test_name": "Pearson Chi-Square",
                "statistic": float(chi2_stat),
                "p_value": float(p_val),
                "effect_size": effect_val,
                "effect_metric": effect_metric,
                "readmitted_summary": readmit_sum,
                "non_readmitted_summary": non_readmit_sum,
                "clinical_interpretation": interp,
            }
        )

    q_values = _benjamini_hochberg([float(item["p_value"]) for item in raw_results])
    results: list[RiskFactorTestResult] = []
    for item, q_val in zip(raw_results, q_values):
        p_val = float(item["p_value"])
        results.append(
            RiskFactorTestResult(
                feature=str(item["feature"]),
                feature_type=str(item["feature_type"]),
                test_name=str(item["test_name"]),
                statistic=round(float(item["statistic"]), 4),
                p_value=p_val,
                fdr_q_value=q_val,
                significant_at_0_05=(q_val < alpha and p_val < alpha),
                effect_size=round(float(item["effect_size"]), 4),
                effect_metric=str(item["effect_metric"]),
                readmitted_summary=str(item["readmitted_summary"]),
                non_readmitted_summary=str(item["non_readmitted_summary"]),
                clinical_interpretation=str(item["clinical_interpretation"]),
            )
        )

    results.sort(key=lambda r: (not r.significant_at_0_05, r.p_value, -r.effect_size))
    return results


def save_hypothesis_report(
    results: Sequence[RiskFactorTestResult],
    output_path: Path,
) -> dict[str, object]:
    """Persist hypothesis testing summary and detailed results to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sig_count = sum(1 for r in results if r.significant_at_0_05)
    payload = {
        "alpha": 0.05,
        "correction_method": "Benjamini-Hochberg FDR",
        "total_features_tested": len(results),
        "significant_features_count": sig_count,
        "results": [asdict(r) for r in results],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
