"""PaySim mobile money fraud dataset adapter.

Dataset: https://www.kaggle.com/datasets/ealaxi/paysim1
6.3M rows, 11 columns, ~1.2% fraud rate.
step (hour), type, amount, balances, isFraud, isFlaggedFraud.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.ml.datasets.base import DatasetAdapter, SplitResult

logger = logging.getLogger("fraud_analyst.datasets.paysim")

_TX_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

_FEATURE_COLUMNS = [
    "amount",
    "amount_log",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "balance_error_orig",
    "balance_error_dest",
    "balance_ratio_orig",
    "amount_to_balance_ratio",
    "hour_of_day",
    "day_of_week",
    "time_bucket",
    # One-hot for tx type
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
]


class PaySimAdapter(DatasetAdapter):
    @property
    def name(self) -> str:
        return "paysim"

    @property
    def display_name(self) -> str:
        return "PaySim (Mobile Money)"

    @property
    def label_column(self) -> str:
        return "isFraud"

    @property
    def temporal_column(self) -> str:
        return "step"

    @property
    def description(self) -> str:
        return (
            "Synthetic mobile money transactions (PaySim simulator). "
            "6.3M transactions across 30 simulated days, ~1.2% fraud rate. "
            "Key signal: balance discrepancies between reported and actual changes."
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
        logger.info("Loading PaySim from %s (may take a moment — 6.3M rows)", raw_path)
        df = pd.read_csv(raw_path)

        # Normalize column names
        col_map = {}
        for c in df.columns:
            cl = c.strip().lower()
            if cl == "isfraud":
                col_map[c] = "isFraud"
            elif cl == "isflaggedfraud":
                col_map[c] = "isFlaggedFraud"
        if col_map:
            df = df.rename(columns=col_map)

        assert "isFraud" in df.columns, f"Missing isFraud column. Found: {list(df.columns)}"
        assert "step" in df.columns, f"Missing step column. Found: {list(df.columns)}"

        # Strict temporal sort
        df = df.sort_values("step", kind="mergesort").reset_index(drop=True)

        split_at = int(len(df) * train_ratio)
        train_df = df.iloc[:split_at].copy()
        stream_df = df.iloc[split_at:].copy()

        # Remap stream steps to simulate 7 days. PaySim step = 1 hour,
        # full dataset spans ~744 steps (31 days). The holdout (~20%)
        # spans ~6 days. We remap to exactly 168 hours (7 days).
        stream_steps = stream_df["step"].values.astype(float)
        if len(stream_steps) > 1:
            s_min, s_max = stream_steps.min(), stream_steps.max()
            raw_span = max(s_max - s_min, 1.0)
            stream_df["step"] = (stream_steps - s_min) / raw_span * 168.0

        output_dir.mkdir(parents=True, exist_ok=True)
        train_path = output_dir / "train.csv"
        stream_path = output_dir / "stream.csv"

        # Save train/stream
        train_df.to_csv(train_path, index=False)
        stream_df.to_csv(stream_path, index=False)

        train_fraud = int(train_df["isFraud"].sum())
        stream_fraud = int(stream_df["isFraud"].sum())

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
            temporal_split_point=f"step={float(train_df['step'].iloc[-1]):.1f}",
            stream_duration_description="7 simulated days (168 hours, remapped from holdout)",
        )
        logger.info(
            "PaySim split: train=%d (fraud=%d), stream=%d (fraud=%d)",
            result.train_rows, result.train_fraud,
            result.stream_rows, result.stream_fraud,
        )
        return result

    def add_training_features(self, df: Any) -> Any:
        out = df.copy()

        # Core numeric features
        out["amount"] = out["amount" if "amount" in out.columns else "Amount"].clip(lower=0).astype(float)
        out["amount_log"] = np.log1p(out["amount"])

        for col in ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]:
            if col not in out.columns:
                # Try case-insensitive match
                for c in df.columns:
                    if c.lower() == col.lower():
                        out[col] = out[c].astype(float)
                        break
                else:
                    out[col] = 0.0
            else:
                out[col] = out[col].astype(float)

        # Balance error: the key fraud signal in PaySim.
        # If amount = 100, old = 500, new should be 400.
        # balance_error_orig = (oldbalanceOrg - newbalanceOrig) - amount
        # Non-zero means the reported balances don't match the transaction.
        out["balance_error_orig"] = (
            out["oldbalanceOrg"] - out["newbalanceOrig"]
        ) - out["amount"]
        out["balance_error_dest"] = (
            out["newbalanceDest"] - out["oldbalanceDest"]
        ) - out["amount"]

        # Ratio features
        out["balance_ratio_orig"] = out["amount"] / (out["oldbalanceOrg"] + 1.0)
        out["amount_to_balance_ratio"] = out["amount"] / (
            out["oldbalanceOrg"] + out["oldbalanceDest"] + 1.0
        )

        # Time features from step (1 step = 1 hour)
        step_col = "step" if "step" in out.columns else "Time"
        out["hour_of_day"] = (out[step_col].astype(float) % 24).astype(int)
        out["day_of_week"] = ((out[step_col].astype(float) // 24) % 7).astype(int)
        out["time_bucket"] = (
            out["hour_of_day"]
            .map(lambda h: 1.0 if 0 <= h <= 5 else (0.6 if 22 <= h <= 23 else 0.0))
            .astype(float)
        )

        # One-hot encode transaction type
        type_col = "type" if "type" in out.columns else None
        for t in _TX_TYPES:
            col_name = f"type_{t}"
            if type_col is not None:
                out[col_name] = (out[type_col].str.upper() == t).astype(float)
            else:
                out[col_name] = 0.0

        # Rename label for consistency
        if "isFraud" in out.columns and "Class" not in out.columns:
            out["Class"] = out["isFraud"].astype(int)

        return out

    def stream_row_to_scorer_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        amount = float(row.get("amount", row.get("Amount", 0)) or 0)
        step = float(row.get("step", row.get("Time", 0)) or 0)

        old_orig = float(row.get("oldbalanceOrg", 0) or 0)
        new_orig = float(row.get("newbalanceOrig", 0) or 0)
        old_dest = float(row.get("oldbalanceDest", 0) or 0)
        new_dest = float(row.get("newbalanceDest", 0) or 0)

        tx: dict[str, Any] = {
            "Time": step * 3600.0,  # Convert hours to seconds for consistency
            "Amount": amount,
            "Class": row.get("isFraud", row.get("Class")),
            "amount": amount,
            "amount_log": float(np.log1p(amount)),
            "oldbalanceOrg": old_orig,
            "newbalanceOrig": new_orig,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            "balance_error_orig": (old_orig - new_orig) - amount,
            "balance_error_dest": (new_dest - old_dest) - amount,
            "balance_ratio_orig": amount / (old_orig + 1.0),
            "amount_to_balance_ratio": amount / (old_orig + old_dest + 1.0),
            "hour_of_day": int(step % 24),
            "day_of_week": int((step // 24) % 7),
            "time_bucket": 1.0 if 0 <= (step % 24) <= 5 else (0.6 if 22 <= (step % 24) <= 23 else 0.0),
        }

        # One-hot type
        tx_type = str(row.get("type", "")).upper()
        for t in _TX_TYPES:
            tx[f"type_{t}"] = 1.0 if tx_type == t else 0.0

        return tx
