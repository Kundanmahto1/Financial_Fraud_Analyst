"""Bank Account Fraud (BAF) dataset adapter.

Dataset: NeurIPS 2022 Bank Account Fraud benchmark on Kaggle.
Expected raw file: Base.csv (or another BAF variant CSV with fraud_bool).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.ml.datasets.base import DatasetAdapter, SplitResult

logger = logging.getLogger("fraud_analyst.datasets.baf")

_PAYMENT_TYPES = ("AA", "AB", "AC", "AD", "AE")
_EMPLOYMENT_STATUSES = ("CA", "CB", "CC", "CD", "CE", "CF", "CG")
_HOUSING_STATUSES = ("BA", "BB", "BC", "BD", "BE", "BF", "BG")
_SOURCES = ("INTERNET", "TELEAPP")
_DEVICE_OS = ("linux", "macintosh", "other", "windows", "x11")

_NUMERIC_FEATURES = [
    "income",
    "name_email_similarity",
    "prev_address_months_count",
    "current_address_months_count",
    "customer_age",
    "days_since_request",
    "intended_balcon_amount",
    "zip_count_4w",
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w",
    "credit_risk_score",
    "email_is_free",
    "phone_home_valid",
    "phone_mobile_valid",
    "bank_months_count",
    "has_other_cards",
    "proposed_credit_limit",
    "foreign_request",
    "session_length_in_minutes",
    "keep_alive_session",
    "device_distinct_emails_8w",
    "device_fraud_count",
    "month",
]

_FEATURE_COLUMNS = [
    "Time",
    "Amount",
    "amount_log",
    "month_norm",
    "income_to_limit_ratio",
    "email_phone_risk",
    *_NUMERIC_FEATURES,
    *[f"payment_type_{value}" for value in _PAYMENT_TYPES],
    *[f"employment_status_{value}" for value in _EMPLOYMENT_STATUSES],
    *[f"housing_status_{value}" for value in _HOUSING_STATUSES],
    *[f"source_{value}" for value in _SOURCES],
    *[f"device_os_{value}" for value in _DEVICE_OS],
]


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        parsed = float(value)
        if np.isfinite(parsed):
            return parsed
    except (TypeError, ValueError):
        pass
    return default


def _series_float(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    series = pd.to_numeric(df[column], errors="coerce")
    return series.replace([np.inf, -np.inf], np.nan).fillna(default).astype(float)


def _normalize(value: Any, *, upper: bool = False) -> str:
    token = str(value or "").strip()
    return token.upper() if upper else token.lower()


class BAFAdapter(DatasetAdapter):
    @property
    def name(self) -> str:
        return "baf"

    @property
    def display_name(self) -> str:
        return "BAF (Bank Account Fraud)"

    @property
    def label_column(self) -> str:
        return "fraud_bool"

    @property
    def temporal_column(self) -> str:
        return "month"

    @property
    def description(self) -> str:
        return (
            "Bank account opening fraud benchmark with identity, device, velocity, "
            "and application-risk signals. The Base.csv variant is used by default."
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
        csv_path = self._resolve_csv_path(raw_path)
        logger.info("Loading BAF from %s", csv_path)
        df = pd.read_csv(csv_path)

        if "fraud_bool" not in df.columns and "Class" in df.columns:
            df["fraud_bool"] = df["Class"].astype(int)
        assert "fraud_bool" in df.columns, f"Missing fraud_bool column. Found: {list(df.columns)}"
        if "month" not in df.columns:
            df["month"] = 0

        df["_row_order"] = np.arange(len(df))
        df = df.sort_values(["month", "_row_order"], kind="mergesort").drop(columns=["_row_order"])
        df = df.reset_index(drop=True)

        split_at = int(len(df) * train_ratio)
        train_df = df.iloc[:split_at].copy()
        stream_df = df.iloc[split_at:].copy()

        output_dir.mkdir(parents=True, exist_ok=True)
        train_path = output_dir / "train.csv"
        stream_path = output_dir / "stream.csv"
        train_df.to_csv(train_path, index=False)
        stream_df.to_csv(stream_path, index=False)

        train_fraud = int(train_df["fraud_bool"].sum())
        stream_fraud = int(stream_df["fraud_bool"].sum())
        split_month = float(train_df["month"].iloc[-1]) if not train_df.empty else 0.0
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
            temporal_split_point=f"month={split_month:.1f}",
            stream_duration_description="Final temporal month window from BAF holdout",
        )
        logger.info(
            "BAF split: train=%d (fraud=%d), stream=%d (fraud=%d)",
            result.train_rows,
            result.train_fraud,
            result.stream_rows,
            result.stream_fraud,
        )
        return result

    def add_training_features(self, df: Any) -> Any:
        out = df.copy()
        if "fraud_bool" in out.columns and "Class" not in out.columns:
            out["Class"] = out["fraud_bool"].astype(int)

        for column in _NUMERIC_FEATURES:
            out[column] = _series_float(out, column)

        out["Time"] = out["month"] * 30.0 * 24.0 * 3600.0
        out["Amount"] = out["proposed_credit_limit"].where(
            out["proposed_credit_limit"] > 0,
            out["intended_balcon_amount"].clip(lower=0),
        )
        out["Amount"] = out["Amount"].clip(lower=0)
        out["amount_log"] = np.log1p(out["Amount"])
        out["month_norm"] = out["month"] / 12.0
        out["income_to_limit_ratio"] = out["income"] / (out["proposed_credit_limit"].abs() + 1.0)
        out["email_phone_risk"] = (
            out["email_is_free"]
            + (1.0 - out["phone_home_valid"].clip(lower=0, upper=1))
            + (1.0 - out["phone_mobile_valid"].clip(lower=0, upper=1))
        )

        self._add_values_one_hot(out, "payment_type", _PAYMENT_TYPES, upper=True)
        self._add_values_one_hot(out, "employment_status", _EMPLOYMENT_STATUSES, upper=True)
        self._add_values_one_hot(out, "housing_status", _HOUSING_STATUSES, upper=True)
        self._add_values_one_hot(out, "source", _SOURCES, upper=True)
        self._add_values_one_hot(out, "device_os", _DEVICE_OS, upper=False)

        for column in _FEATURE_COLUMNS:
            if column not in out.columns:
                out[column] = 0.0
            out[column] = _series_float(out, column)
        return out

    def stream_row_to_scorer_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        month = _safe_float(row.get("month", 0.0))
        proposed_limit = _safe_float(row.get("proposed_credit_limit", 0.0))
        intended_balance = _safe_float(row.get("intended_balcon_amount", 0.0))
        amount = proposed_limit if proposed_limit > 0 else max(0.0, intended_balance)

        tx: dict[str, Any] = {
            "Time": month * 30.0 * 24.0 * 3600.0,
            "Amount": max(0.0, amount),
            "Class": row.get("fraud_bool", row.get("Class")),
            "amount_log": float(np.log1p(max(0.0, amount))),
            "month_norm": month / 12.0,
        }

        for column in _NUMERIC_FEATURES:
            tx[column] = _safe_float(row.get(column))

        tx["income_to_limit_ratio"] = tx["income"] / (abs(tx["proposed_credit_limit"]) + 1.0)
        tx["email_phone_risk"] = (
            tx["email_is_free"]
            + (1.0 - max(0.0, min(1.0, tx["phone_home_valid"])))
            + (1.0 - max(0.0, min(1.0, tx["phone_mobile_valid"])))
        )

        self._row_values_one_hot(tx, row, "payment_type", _PAYMENT_TYPES, upper=True)
        self._row_values_one_hot(tx, row, "employment_status", _EMPLOYMENT_STATUSES, upper=True)
        self._row_values_one_hot(tx, row, "housing_status", _HOUSING_STATUSES, upper=True)
        self._row_values_one_hot(tx, row, "source", _SOURCES, upper=True)
        self._row_values_one_hot(tx, row, "device_os", _DEVICE_OS, upper=False)

        for column in _FEATURE_COLUMNS:
            tx.setdefault(column, 0.0)
        return tx

    def _resolve_csv_path(self, raw_path: Path) -> Path:
        if raw_path.is_dir():
            for name in ("Base.csv", "base.csv"):
                candidate = raw_path / name
                if candidate.exists():
                    return candidate
            csvs = sorted(raw_path.rglob("*.csv"))
            if csvs:
                return csvs[0]
        return raw_path

    @staticmethod
    def _add_values_one_hot(
        out: pd.DataFrame,
        source_column: str,
        values: tuple[str, ...],
        *,
        upper: bool,
    ) -> None:
        if source_column in out.columns:
            series = out[source_column].fillna("").astype(str).str.strip()
            normalized = series.str.upper() if upper else series.str.lower()
        else:
            normalized = pd.Series("", index=out.index)
        for value in values:
            token = value.upper() if upper else value.lower()
            out[f"{source_column}_{value}"] = (normalized == token).astype(float)

    @staticmethod
    def _row_values_one_hot(
        tx: dict[str, Any],
        row: dict[str, Any],
        source_column: str,
        values: tuple[str, ...],
        *,
        upper: bool,
    ) -> None:
        token = _normalize(row.get(source_column), upper=upper)
        for value in values:
            expected = value.upper() if upper else value.lower()
            tx[f"{source_column}_{value}"] = 1.0 if token == expected else 0.0
