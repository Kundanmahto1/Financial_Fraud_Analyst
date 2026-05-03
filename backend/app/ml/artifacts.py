from __future__ import annotations

import math
from pathlib import Path
from typing import Any


class ModelArtifact:
    def __init__(self, artifact: dict[str, Any]) -> None:
        self.artifact = artifact
        self.model = artifact["model"]
        self.selected_model = str(artifact.get("selected_model", "trained_model"))
        self.feature_columns: list[str] = list(artifact["feature_columns"])
        self.threshold = float(artifact.get("threshold", 0.5))
        self.normal_profile = artifact.get("normal_profile", {})
        self.shap_estimator = artifact.get("shap_estimator")

    def probability(self, features: dict[str, Any]) -> float:
        values = [[self._feature_value(column, features) for column in self.feature_columns]]
        if hasattr(self.model, "predict_proba"):
            return float(self.model.predict_proba(values)[0][1])
        if hasattr(self.model, "decision_function"):
            score = float(self.model.decision_function(values)[0])
            return 1.0 / (1.0 + math.exp(-score))
        return float(self.model.predict(values)[0])

    def anomaly_score(self, features: dict[str, Any]) -> float | None:
        mean = self.normal_profile.get("mean")
        std = self.normal_profile.get("std")
        p95 = float(self.normal_profile.get("p95", 1.0))
        p999 = float(self.normal_profile.get("p999", max(p95, 1.0)))
        if not mean or not std:
            return None

        z_values = []
        for column in self.feature_columns:
            center = float(mean.get(column, 0.0))
            scale = max(float(std.get(column, 1.0)), 1e-6)
            value = self._feature_value(column, features)
            z_values.append(abs((value - center) / scale))

        anomaly = sum(z_values) / max(len(z_values), 1)
        if p999 <= p95:
            return max(0.0, min(100.0, anomaly / max(p95, 1e-6) * 70.0))
        return max(0.0, min(100.0, 50.0 + ((anomaly - p95) / (p999 - p95)) * 50.0))

    def threshold_score(self, probability: float) -> float:
        if probability < self.threshold:
            return max(0.0, min(49.99, probability / max(self.threshold, 1e-9) * 49.99))
        return min(
            100.0,
            50.0
            + ((probability - self.threshold) / max(1.0 - self.threshold, 1e-9)) * 50.0,
        )

    def _feature_value(self, column: str, features: dict[str, Any]) -> float:
        if column == "amount_zscore_global":
            mean = self.normal_profile.get("mean", {})
            std = self.normal_profile.get("std", {})
            amount_mean = float(mean.get("Amount", 0.0))
            amount_std = max(float(std.get("Amount", 1.0)), 1e-6)
            return (float(features.get("Amount", 0.0) or 0.0) - amount_mean) / amount_std
        return float(features.get(column, 0.0) or 0.0)


def load_model_artifact(models_dir: Path) -> ModelArtifact | None:
    try:
        import joblib
    except ImportError:
        return None

    artifact_path = models_dir / "fraud_model.joblib"
    if not artifact_path.exists():
        return None

    try:
        artifact = joblib.load(artifact_path)
    except Exception:
        return None
    return ModelArtifact(artifact)
