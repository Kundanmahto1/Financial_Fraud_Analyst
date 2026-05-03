"""Vectorized track scores (0–100) for meta-learner training — aligns with scoring heuristics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


def _clamp(x: np.ndarray, low: float = 0.0, high: float = 100.0) -> np.ndarray:
    return np.clip(x, low, high)


def vectorized_threshold_score(proba: np.ndarray, threshold: float) -> np.ndarray:
    t = max(threshold, 1e-9)
    low = np.minimum(49.99, proba / t * 49.99)
    high = 50.0 + (proba - threshold) / max(1.0 - threshold, 1e-9) * 50.0
    return np.where(proba < threshold, low, np.clip(high, 50.0, 100.0))


def _amount_z(df: Any) -> np.ndarray:
    if "amount_zscore" in df.columns:
        return df["amount_zscore"].to_numpy(dtype=float)
    return df["amount_zscore_global"].to_numpy(dtype=float)


def classical_heuristic_scores(df: Any) -> np.ndarray:
    """Rule-based classical 0–100 (when no ML artifact)."""
    v14 = df["V14"].to_numpy(dtype=float)
    v12 = df["V12"].to_numpy(dtype=float)
    v17 = df["V17"].to_numpy(dtype=float)
    v10 = df["V10"].to_numpy(dtype=float)
    v7 = df["V7"].to_numpy(dtype=float)
    v4 = df["V4"].to_numpy(dtype=float)
    az = _amount_z(df)
    tb = df["time_bucket"].to_numpy(dtype=float)
    rfr = (
        df["rolling_fraud_rate"].to_numpy(dtype=float)
        if "rolling_fraud_rate" in df.columns
        else np.zeros(len(df))
    )
    raw = (
        -1.35 * v14
        - 0.95 * v12
        - 0.80 * v17
        - 0.45 * v10
        + 0.35 * np.abs(v7)
        + 0.45 * v4
        + 0.70 * az
        + 0.70 * tb
        + 1.60 * rfr
        - 2.55
    )
    return _clamp(_sigmoid(raw) * 100.0)


def tab_track_scores(df: Any) -> np.ndarray:
    v14 = df["V14"].to_numpy(dtype=float)
    v12 = df["V12"].to_numpy(dtype=float)
    v4 = df["V4"].to_numpy(dtype=float)
    v10 = df["V10"].to_numpy(dtype=float)
    v2 = df["V2"].to_numpy(dtype=float)
    v7 = df["V7"].to_numpy(dtype=float)
    az = _amount_z(df)
    tb = df["time_bucket"].to_numpy(dtype=float)
    i1 = np.maximum(-v14, 0.0) * np.maximum(-v12, 0.0)
    i2 = np.maximum(v4, 0.0) * np.maximum(-v10, 0.0)
    i3 = np.abs(v2 * v7)
    raw = (
        i1 / 8.0
        + i2 / 6.5
        + i3 / 14.0
        + np.maximum(az, 0.0) * 0.45
        + tb * 0.35
        - 1.45
    )
    return _clamp(_sigmoid(raw) * 100.0)


def sequence_static_scores(df: Any) -> np.ndarray:
    """Sequence track with empty history (batch proxy)."""
    vel = df["tx_velocity"].to_numpy(dtype=float) if "tx_velocity" in df.columns else np.zeros(len(df))
    tb = df["time_bucket"].to_numpy(dtype=float)
    base = 18.0 + np.minimum(vel * 0.8, 12.0)
    raw = 0.50 * np.minimum(vel / 8.0, 2.5) + 0.45 * tb - 0.8
    return _clamp(np.maximum(base * 0.5 + _sigmoid(raw) * 50.0, base))


def autoencoder_heuristic_scores(df: Any) -> np.ndarray:
    cols = ["V14", "V12", "V17", "V10", "V7", "V3", "V16"]
    err = sum(np.abs(df[c].to_numpy(dtype=float)) for c in cols if c in df.columns)
    az = _amount_z(df)
    err = err + np.maximum(az, 0.0) * 1.25
    raw = err / 4.2 - 1.75
    return _clamp(_sigmoid(raw) * 100.0)


def build_meta_feature_matrix(
    df: Any,
    supervised_proba: np.ndarray,
    threshold: float,
    autoencoder_mse_norm: np.ndarray | None,
) -> np.ndarray:
    """Rows: [classical 0-100, ae 0-100, seq 0-100, tab 0-100] scaled to [0,1]."""
    classical = vectorized_threshold_score(supervised_proba, threshold)
    ae = (
        _clamp(autoencoder_mse_norm * 100.0)
        if autoencoder_mse_norm is not None
        else autoencoder_heuristic_scores(df)
    )
    seq = sequence_static_scores(df)
    tab = tab_track_scores(df)
    return np.column_stack([classical / 100.0, ae / 100.0, seq / 100.0, tab / 100.0])
