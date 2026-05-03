from __future__ import annotations

from typing import Any

import numpy as np

from app.ml.column_contract import MODEL_FEATURE_COLUMNS


def _row_matrix(features: dict[str, Any], feature_columns: list[str] | None = None) -> np.ndarray:
    columns = feature_columns or list(MODEL_FEATURE_COLUMNS)
    return np.array(
        [[float(features.get(col, 0.0) or 0.0) for col in columns]],
        dtype=np.float64,
    )


def tree_shap_values(
    model: Any,
    features: dict[str, Any],
    feature_columns: list[str] | None = None,
) -> dict[str, Any] | None:
    """Return SHAP values for tree models; None if unavailable."""
    try:
        import shap
    except ImportError:
        return None
    if model is None:
        return None
    try:
        X = _row_matrix(features, feature_columns)
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        sv = np.asarray(sv).reshape(-1)
        names = feature_columns or list(MODEL_FEATURE_COLUMNS)
        pairs = sorted(
            zip(names, sv.tolist()),
            key=lambda t: abs(t[1]),
            reverse=True,
        )[:12]
        return {
            "source": "shap.TreeExplainer",
            "feature_shap": [{"feature": n, "shap": round(float(v), 6)} for n, v in pairs],
        }
    except Exception:
        return None
