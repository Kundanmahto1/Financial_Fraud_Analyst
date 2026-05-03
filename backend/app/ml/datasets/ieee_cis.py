"""IEEE-CIS fraud detection dataset adapter.

Dataset: Kaggle IEEE-CIS Fraud Detection competition.
Expected raw files:
  - train_transaction.csv
  - train_identity.csv (optional, merged when present)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.ml.datasets.base import DatasetAdapter, SplitResult

logger = logging.getLogger("fraud_analyst.datasets.ieee_cis")

_PRODUCT_VALUES = ("C", "H", "R", "S", "W")
_CARD4_VALUES = {
    "american express": "card4_american_express",
    "discover": "card4_discover",
    "mastercard": "card4_mastercard",
    "visa": "card4_visa",
}
_CARD6_VALUES = {
    "charge card": "card6_charge_card",
    "credit": "card6_credit",
    "debit": "card6_debit",
    "debit or credit": "card6_debit_or_credit",
}
_EMAIL_VALUES = {
    "anonymous.com": "P_emaildomain_anonymous",
    "gmail.com": "P_emaildomain_gmail",
    "hotmail.com": "P_emaildomain_hotmail",
    "icloud.com": "P_emaildomain_icloud",
    "outlook.com": "P_emaildomain_outlook",
    "yahoo.com": "P_emaildomain_yahoo",
}

_C_FEATURES = [f"C{i}" for i in range(1, 15)]
_D_FEATURES = [f"D{i}" for i in range(1, 16)]
_ID_FEATURES = [f"id_{i:02d}" for i in range(1, 12)]
_V_FEATURES = [
    "V1", "V3", "V4", "V6", "V8", "V11", "V13", "V14", "V17", "V20",
    "V23", "V26", "V27", "V30", "V36", "V37", "V40", "V44", "V47",
    "V48", "V54", "V56", "V59", "V62", "V65", "V67", "V70", "V76",
    "V78", "V80", "V82", "V86", "V87", "V91", "V96", "V99", "V102",
    "V127", "V130", "V133", "V136", "V160", "V165", "V187", "V189",
    "V201", "V203", "V207", "V209", "V210", "V221", "V234", "V257",
    "V258", "V261", "V264", "V266", "V267", "V271", "V274", "V277",
    "V281", "V283", "V285", "V289", "V291", "V294", "V303", "V307",
    "V310", "V312", "V314", "V317", "V320",
]

_NUMERIC_FEATURES = [
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
]

_FEATURE_COLUMNS = [
    "Time",
    "Amount",
    "amount_log",
    "hour",
    "day",
    "amount_to_card1_ratio",
    *_NUMERIC_FEATURES,
    *_C_FEATURES,
    *_D_FEATURES,
    *_ID_FEATURES,
    *_V_FEATURES,
    *[f"ProductCD_{value}" for value in _PRODUCT_VALUES],
    *_CARD4_VALUES.values(),
    *_CARD6_VALUES.values(),
    *_EMAIL_VALUES.values(),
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


class IEEECISAdapter(DatasetAdapter):
    @property
    def name(self) -> str:
        return "ieee_cis"

    @property
    def display_name(self) -> str:
        return "IEEE-CIS (E-Commerce)"

    @property
    def label_column(self) -> str:
        return "isFraud"

    @property
    def temporal_column(self) -> str:
        return "TransactionDT"

    @property
    def description(self) -> str:
        return (
            "E-commerce fraud transactions from the IEEE-CIS Kaggle competition. "
            "Uses transaction amount, card/address signals, device identity fields, "
            "and a compact subset of anonymized V features."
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
        transaction_path = self._resolve_transaction_path(raw_path)
        logger.info("Loading IEEE-CIS transactions from %s", transaction_path)
        df = pd.read_csv(transaction_path)

        assert "isFraud" in df.columns, f"Missing isFraud column. Found: {list(df.columns)}"
        assert "TransactionDT" in df.columns, "Missing TransactionDT column."

        identity_path = transaction_path.parent / "train_identity.csv"
        if identity_path.exists() and "TransactionID" in df.columns:
            identity_cols = pd.read_csv(identity_path, nrows=0).columns
            usecols = [col for col in ["TransactionID", *_ID_FEATURES] if col in identity_cols]
            if len(usecols) > 1:
                logger.info("Merging IEEE-CIS identity columns from %s", identity_path)
                identity = pd.read_csv(identity_path, usecols=usecols)
                df = df.merge(identity, on="TransactionID", how="left")

        df = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)

        split_at = int(len(df) * train_ratio)
        train_df = df.iloc[:split_at].copy()
        stream_df = df.iloc[split_at:].copy()

        stream_times = stream_df["TransactionDT"].to_numpy(dtype=float)
        if len(stream_times) > 1:
            t_min, t_max = float(stream_times.min()), float(stream_times.max())
            raw_span = max(t_max - t_min, 1.0)
            stream_df["TransactionDT"] = (stream_times - t_min) / raw_span * (7 * 24 * 3600.0)

        output_dir.mkdir(parents=True, exist_ok=True)
        train_path = output_dir / "train.csv"
        stream_path = output_dir / "stream.csv"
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
            temporal_split_point=f"TransactionDT={float(train_df['TransactionDT'].iloc[-1]):.1f}",
            stream_duration_description="7 simulated days remapped from temporal holdout",
        )
        logger.info(
            "IEEE-CIS split: train=%d (fraud=%d), stream=%d (fraud=%d)",
            result.train_rows,
            result.train_fraud,
            result.stream_rows,
            result.stream_fraud,
        )
        return result

    def add_training_features(self, df: Any) -> Any:
        out = df.copy()
        out["Time"] = _series_float(out, "TransactionDT")
        out["Amount"] = _series_float(out, "TransactionAmt").clip(lower=0)
        out["amount_log"] = np.log1p(out["Amount"])
        out["hour"] = ((out["Time"] // 3600) % 24).astype(int)
        out["day"] = ((out["Time"] // 86400) % 7).astype(int)

        for column in [*_NUMERIC_FEATURES, *_C_FEATURES, *_D_FEATURES, *_ID_FEATURES, *_V_FEATURES]:
            out[column] = _series_float(out, column)

        out["amount_to_card1_ratio"] = out["Amount"] / (out["card1"].abs() + 1.0)

        product = out["ProductCD"].fillna("").astype(str).str.upper() if "ProductCD" in out else ""
        for value in _PRODUCT_VALUES:
            out[f"ProductCD_{value}"] = (product == value).astype(float) if hasattr(product, "astype") else 0.0

        self._add_mapping_one_hot(out, "card4", _CARD4_VALUES)
        self._add_mapping_one_hot(out, "card6", _CARD6_VALUES)
        self._add_mapping_one_hot(out, "P_emaildomain", _EMAIL_VALUES)

        if "isFraud" in out.columns and "Class" not in out.columns:
            out["Class"] = out["isFraud"].astype(int)

        for column in _FEATURE_COLUMNS:
            if column not in out.columns:
                out[column] = 0.0
            out[column] = _series_float(out, column)
        return out

    def stream_row_to_scorer_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        time_value = _safe_float(row.get("TransactionDT", row.get("Time", 0.0)))
        amount = max(0.0, _safe_float(row.get("TransactionAmt", row.get("Amount", 0.0))))
        hour = int((time_value // 3600) % 24)

        tx: dict[str, Any] = {
            "Time": time_value,
            "Amount": amount,
            "Class": row.get("isFraud", row.get("Class")),
            "amount_log": float(np.log1p(amount)),
            "hour": float(hour),
            "day": float((time_value // 86400) % 7),
        }

        for column in [*_NUMERIC_FEATURES, *_C_FEATURES, *_D_FEATURES, *_ID_FEATURES, *_V_FEATURES]:
            tx[column] = _safe_float(row.get(column))
        tx["amount_to_card1_ratio"] = amount / (abs(tx.get("card1", 0.0)) + 1.0)

        product = _normalize(row.get("ProductCD"), upper=True)
        for value in _PRODUCT_VALUES:
            tx[f"ProductCD_{value}"] = 1.0 if product == value else 0.0

        self._row_mapping_one_hot(tx, row, "card4", _CARD4_VALUES)
        self._row_mapping_one_hot(tx, row, "card6", _CARD6_VALUES)
        self._row_mapping_one_hot(tx, row, "P_emaildomain", _EMAIL_VALUES)

        for column in _FEATURE_COLUMNS:
            tx.setdefault(column, 0.0)
        return tx

    def _resolve_transaction_path(self, raw_path: Path) -> Path:
        if raw_path.is_dir():
            candidate = raw_path / "train_transaction.csv"
            if candidate.exists():
                return candidate
            matches = list(raw_path.rglob("train_transaction.csv"))
            if matches:
                return matches[0]
        return raw_path

    @staticmethod
    def _add_mapping_one_hot(
        out: pd.DataFrame, source_column: str, mapping: dict[str, str]
    ) -> None:
        if source_column in out.columns:
            normalized = out[source_column].fillna("").astype(str).str.strip().str.lower()
        else:
            normalized = pd.Series("", index=out.index)
        for raw_value, feature_name in mapping.items():
            out[feature_name] = (normalized == raw_value).astype(float)

    @staticmethod
    def _row_mapping_one_hot(
        tx: dict[str, Any],
        row: dict[str, Any],
        source_column: str,
        mapping: dict[str, str],
    ) -> None:
        value = _normalize(row.get(source_column))
        for raw_value, feature_name in mapping.items():
            tx[feature_name] = 1.0 if value == raw_value else 0.0
