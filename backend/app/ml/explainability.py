from __future__ import annotations

from typing import Any


FEATURE_WEIGHTS = {
    "V14": -1.45,
    "V12": -1.05,
    "V17": -0.95,
    "V10": -0.60,
    "V4": 0.55,
    "V11": 0.45,
    "amount_zscore": 0.80,
    "time_bucket": 0.70,
    "tx_velocity": 0.10,
    "rolling_fraud_rate": 1.20,
}


def build_explanation(
    features: dict[str, Any],
    model_scores: dict[str, float],
    final_score: float,
    *,
    tree_shap: dict[str, Any] | None = None,
) -> dict[str, Any]:
    contributions = []
    for feature, weight in FEATURE_WEIGHTS.items():
        value = float(features.get(feature, 0.0) or 0.0)
        impact = value * weight
        if feature == "tx_velocity":
            impact = min(value / 10.0, 3.0) * weight
        contributions.append(
            {
                "feature": feature,
                "value": round(value, 4),
                "impact": round(impact, 4),
                "direction": "raises risk" if impact >= 0 else "lowers risk",
            }
        )

    contributions.sort(key=lambda item: abs(item["impact"]), reverse=True)
    top_driver = contributions[0]["feature"] if contributions else "model agreement"

    out: dict[str, Any] = {
        "baseline_score": 18.0,
        "final_score": round(final_score, 2),
        "top_driver": top_driver,
        "feature_contributions": contributions[:10],
        "model_agreement": round(
            sum(1 for value in model_scores.values() if value >= 50)
            / max(len(model_scores), 1),
            2,
        ),
        "narrative": (
            f"{top_driver} contributed the strongest risk movement while the "
            "ensemble combined supervised, reconstruction, sequence, and "
            "attention-style signals."
        ),
    }
    if tree_shap:
        out["tree_shap"] = tree_shap
    return out

