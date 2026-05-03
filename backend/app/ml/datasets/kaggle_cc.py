"""Kaggle Credit Card Fraud dataset adapter.

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
284,807 rows, 31 columns (Time, V1-V28, Amount, Class), 492 frauds (0.17%).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.ml.datasets.base import DatasetAdapter, SplitResult
from app.ml.feature_engineering import PCA_FEATURES, hour_risk_tier

logger = logging.getLogger("fraud_analyst.datasets.kaggle_cc")

_FEATURE_COLUMNS = [
    "Time",
    "Amount",
    *PCA_FEATURES,
    "amount_log",
    "hour",
    "time_bucket",
    "amount_zscore_global",
]


class KaggleCCAdapter(DatasetAdapter):
    @property
    def name(self) -> str:
        return "kaggle_cc"

    @property
    def display_name(self) -> str:
        return "Credit Card (Kaggle)"

    @property
    def label_column(self) -> str:
        return "Class"

    @property
    def temporal_column(self) -> str:
        return "Time"

    @property
    def description(self) -> str:
        return (
            "European cardholder transactions over 2 days. "
            "Features V1–V28 are PCA-transformed for privacy. "
            "284,807 transactions, 492 frauds (0.17%)."
        )

    def feature_columns(self) -> list[str]:
        return list(_FEATURE_COLUMNS)

    def load_and_split(
        self,
        raw_path: Path,
        output_dir: Path,
        *,
        train_ratio: float = 0.80,
    ) -> SplitResult:
        df = pd.read_csv(raw_path)
        assert "Class" in df.columns, "Missing Class column in Kaggle CC dataset"
        assert "Time" in df.columns, "Missing Time column in Kaggle CC dataset"

        # Strict temporal sort
        df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)

        split_at = int(len(df) * train_ratio)
        train_df = df.iloc[:split_at].copy()
        stream_df = df.iloc[split_at:].copy()

        # Remap stream timestamps to simulate 7 days of activity.
        # The raw Time column spans ~2 days. We spread the stream holdout
        # over 604,800 seconds (7 days) with realistic inter-tx gaps.
        stream_times = stream_df["Time"].values
        if len(stream_times) > 1:
            t_min, t_max = stream_times.min(), stream_times.max()
            raw_span = max(t_max - t_min, 1.0)
            week_seconds = 7 * 24 * 3600.0
            stream_df["Time"] = (stream_times - t_min) / raw_span * week_seconds

        output_dir.mkdir(parents=True, exist_ok=True)
        train_path = output_dir / "train.csv"
        stream_path = output_dir / "stream.csv"
        train_df.to_csv(train_path, index=False)
        stream_df.to_csv(stream_path, index=False)

        train_fraud = int(train_df["Class"].sum())
        stream_fraud = int(stream_df["Class"].sum())

        result = SplitResult(
            dataset_type=self.name,
            train_path=train_path,
            stream_path=stream_path,
            train_rows=len(train_df),
            stream_rows=len(stream_df),
            train_fraud=train_fraud,
            stream_fraud=stream_fraud,
            train_fraud_rate=round(train_fraud / max(len(train_df), 1), 6),
            stream_fraud_rate=round(stream_fraud / max(len(stream_df), 1), 6),
            temporal_split_point=f"Time={float(train_df['Time'].iloc[-1]):.1f}",
            stream_duration_description="7 simulated days (remapped from ~0.4 day holdout)",
        )
        logger.info(
            "Kaggle CC split: train=%d (fraud=%d), stream=%d (fraud=%d)",
            result.train_rows, result.train_fraud,
            result.stream_rows, result.stream_fraud,
        )
        return result

    def add_training_features(self, df: Any) -> Any:
        out = df.copy()
        out["Amount"] = out["Amount"].clip(lower=0)
        out["amount_log"] = np.log1p(out["Amount"])
        out["hour"] = ((out["Time"] // 3600) % 24).astype(int)
        out["time_bucket"] = out["hour"].map(hour_risk_tier).astype(float)
        amount_std = float(out["Amount"].std()) or 1.0
        out["amount_zscore_global"] = (
            out["Amount"] - float(out["Amount"].mean())
        ) / amount_std
        return out

    def stream_row_to_scorer_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        tx: dict[str, Any] = {
            "Time": float(row.get("Time", 0)),
            "Amount": float(row.get("Amount", 0)),
            "Class": row.get("Class"),
        }
        for f in PCA_FEATURES:
            tx[f] = float(row.get(f, 0) or 0)
        return tx
