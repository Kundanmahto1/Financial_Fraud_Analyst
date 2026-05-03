"""Training/inference feature column order — no heavy deps (numpy/pandas)."""

from __future__ import annotations

from app.ml.feature_engineering import PCA_FEATURES

MODEL_FEATURE_COLUMNS = [
    "Time",
    "Amount",
    *PCA_FEATURES,
    "amount_log",
    "hour",
    "time_bucket",
    "amount_zscore_global",
]
