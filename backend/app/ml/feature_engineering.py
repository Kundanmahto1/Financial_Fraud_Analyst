from __future__ import annotations

import hashlib
import math
from collections import deque
from datetime import datetime, timezone
from statistics import mean, pstdev
from typing import Any


PCA_FEATURES = tuple(f"V{i}" for i in range(1, 29))
BASE_FEATURES = ("Time", "Amount", *PCA_FEATURES)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_timestamp(raw: dict[str, Any]) -> float:
    live_timestamp = raw.get("live_timestamp") or raw.get("event_time")
    if isinstance(live_timestamp, str):
        try:
            normalized = live_timestamp.replace("Z", "+00:00")
            return datetime.fromisoformat(normalized).timestamp()
        except ValueError:
            pass
    if "timestamp" in raw:
        return safe_float(raw.get("timestamp"), datetime.now(timezone.utc).timestamp())
    return datetime.now(timezone.utc).timestamp()


def hour_from_transaction_time(raw: dict[str, Any], timestamp: float) -> int:
    if "Time" in raw:
        seconds = int(safe_float(raw.get("Time"), 0.0))
        return (seconds // 3600) % 24
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).hour


def hour_risk_tier(hour: int) -> float:
    if hour in {0, 1, 2, 3, 4, 23}:
        return 1.0
    if hour in {5, 6, 21, 22}:
        return 0.65
    if hour in {11, 12, 13, 14, 15, 16, 17}:
        return 0.2
    return 0.4


def pseudo_user_id(features: dict[str, float]) -> str:
    buckets = [
        round(features.get("V1", 0.0), 1),
        round(features.get("V2", 0.0), 1),
        round(features.get("V3", 0.0), 1),
        round(features.get("V4", 0.0), 1),
    ]
    digest = hashlib.sha1("|".join(map(str, buckets)).encode("utf-8")).hexdigest()
    return f"pu_{digest[:8]}"


class RollingFeatureState:
    """Small state holder for stream-aware engineered features."""

    def __init__(self) -> None:
        self.recent_timestamps: deque[float] = deque(maxlen=2000)
        self.recent_amounts: deque[float] = deque(maxlen=500)
        self.recent_fraud_flags: deque[int] = deque(maxlen=100)

    def transform(self, raw: dict[str, Any]) -> dict[str, Any]:
        timestamp = parse_timestamp(raw)
        amount = max(0.0, safe_float(raw.get("Amount"), 0.0))
        hour = hour_from_transaction_time(raw, timestamp)

        while self.recent_timestamps and timestamp - self.recent_timestamps[0] > 60:
            self.recent_timestamps.popleft()

        if len(self.recent_amounts) >= 10:
            amount_mean = mean(self.recent_amounts)
            amount_std = pstdev(self.recent_amounts) or 1.0
        else:
            amount_mean = 88.35
            amount_std = 250.12

        features: dict[str, Any] = {
            "Time": safe_float(raw.get("Time"), 0.0),
            "Amount": amount,
            "amount_log": math.log1p(amount),
            "amount_zscore": (amount - amount_mean) / amount_std,
            "tx_velocity": float(len(self.recent_timestamps)),
            "hour": float(hour),
            "time_bucket": hour_risk_tier(hour),
            "rolling_fraud_rate": (
                sum(self.recent_fraud_flags) / len(self.recent_fraud_flags)
                if self.recent_fraud_flags
                else 0.0
            ),
            "timestamp": timestamp,
        }

        for name in PCA_FEATURES:
            features[name] = safe_float(raw.get(name), 0.0)

        # Pass through any extra numeric keys from the raw input that we haven't
        # already set.  This lets adapter-injected features (e.g. PaySim's
        # balance_error_orig, type_TRANSFER) survive through to the model artifact.
        _skip = {"tx_id", "id", "live_timestamp", "event_time", "Class", "isFraud",
                 "pseudo_user_id", "type", "nameOrig", "nameDest", "isFlaggedFraud"}
        for key, val in raw.items():
            if key not in features and key not in _skip:
                numeric = safe_float(val, None)
                if numeric is not None:
                    features[key] = numeric

        features["pseudo_user_id"] = pseudo_user_id(features)
        return features

    def update(self, timestamp: float, amount: float, fraud_flag: int) -> None:
        self.recent_timestamps.append(timestamp)
        self.recent_amounts.append(amount)
        self.recent_fraud_flags.append(1 if fraud_flag else 0)

