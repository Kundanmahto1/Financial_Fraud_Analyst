from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.ml.column_contract import MODEL_FEATURE_COLUMNS
from app.ml.feature_engineering import hour_risk_tier


def add_training_features(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output["Amount"] = output["Amount"].clip(lower=0)
    output["amount_log"] = np.log1p(output["Amount"])
    output["hour"] = ((output["Time"] // 3600) % 24).astype(int)
    output["time_bucket"] = output["hour"].map(hour_risk_tier).astype(float)
    amount_std = float(output["Amount"].std()) or 1.0
    output["amount_zscore_global"] = (output["Amount"] - float(output["Amount"].mean())) / amount_std
    return output


def feature_row_from_stream(features: dict[str, Any]) -> dict[str, float]:
    row: dict[str, float] = {}
    for column in MODEL_FEATURE_COLUMNS:
        if column == "amount_zscore_global":
            row[column] = float(features.get("amount_zscore", 0.0) or 0.0)
        else:
            row[column] = float(features.get(column, 0.0) or 0.0)
    return row

