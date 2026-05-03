from __future__ import annotations

import math
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from app.ml.autoencoder_torch import TorchAutoencoderScorer
from app.ml.shap_support import tree_shap_values
from app.ops.scoring_manifest import build_scoring_manifest

from .artifacts import ModelArtifact, load_model_artifact
from .explainability import build_explanation
from .feature_engineering import RollingFeatureState


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1 / (1 + z)
    z = math.exp(value)
    return z / (1 + z)


def risk_status(score: float) -> str:
    if score >= 85:
        return "CRITICAL"
    if score >= 70:
        return "HIGH"
    if score >= 50:
        return "MEDIUM"
    if score >= 30:
        return "LOW"
    return "NORMAL"


class FraudScorer:
    """Deterministic ensemble used by the live demo and backend API.

    The class mirrors the planned production architecture while staying runnable
    without heavyweight model artifacts. Trained estimators can later replace
    each track behind the same score contract.
    """

    def __init__(
        self,
        alert_threshold: float = 50.0,
        models_dir: Path | None = None,
        *,
        environment: str = "development",
        deployment_id: str = "local",
        api_version: str = "0.2.0",
        dataset_type: str = "kaggle_cc",
    ) -> None:
        self.alert_threshold = alert_threshold
        self.dataset_type = dataset_type
        
        try:
            from app.ml.datasets.registry import get_adapter
            self.adapter = get_adapter(dataset_type)
        except (ImportError, ValueError):
            self.adapter = None

        self.feature_state = RollingFeatureState()
        
        if models_dir is not None:
            models_dir = models_dir / dataset_type

        self.model_artifact: ModelArtifact | None = (
            load_model_artifact(models_dir) if models_dir is not None else None
        )
        self.user_history: dict[str, deque[dict[str, float]]] = defaultdict(
            lambda: deque(maxlen=12)
        )
        trained_name = (
            self.model_artifact.selected_model if self.model_artifact is not None else None
        )
        offline_threshold = (
            float(self.model_artifact.threshold) if self.model_artifact is not None else None
        )
        self._manifest_base = build_scoring_manifest(
            models_dir,
            environment=environment,
            deployment_id=deployment_id,
            api_version=api_version,
            selected_model_from_artifact=trained_name,
            offline_probability_threshold=offline_threshold,
        )
        self._torch_ae = (
            TorchAutoencoderScorer(models_dir) if models_dir is not None else None
        )
        self._meta_model: Any = None
        if models_dir is not None:
            meta_path = models_dir / "meta_learner.joblib"
            if meta_path.exists():
                try:
                    import joblib

                    blob = joblib.load(meta_path)
                    self._meta_model = blob.get("model") if isinstance(blob, dict) else blob
                except Exception:
                    self._meta_model = None

    def score(self, raw: dict[str, Any]) -> dict[str, Any]:
        # 1. Let adapter translate raw CSV columns to scorer-friendly dict
        if self.adapter is not None:
            adapted = self.adapter.stream_row_to_scorer_dict(raw)
            # Preserve metadata keys the adapter doesn't touch
            for k in ("tx_id", "live_timestamp", "id"):
                if k in raw and k not in adapted:
                    adapted[k] = raw[k]
            raw_for_features = adapted
        else:
            raw_for_features = raw

        # 2. Apply rolling feature engineering (works on Time/Amount/V* keys)
        features = self.feature_state.transform(raw_for_features)
        user_id = str(features["pseudo_user_id"])
        history = self.user_history[user_id]
        model_probability: float | None = None

        if self.model_artifact is not None:
            try:
                model_probability = self.model_artifact.probability(features)
                classical = self.model_artifact.threshold_score(model_probability)
            except Exception:
                classical = self._classical_track(features)
        else:
            classical = self._classical_track(features)
        autoencoder = self._autoencoder_track(features)
        sequence = self._sequence_track(features, history)
        tab_transformer = self._tab_transformer_track(features)
        if self.model_artifact is not None:
            final_score = self._trained_meta_learner(
                supervised=classical,
                autoencoder=autoencoder,
                sequence=sequence,
                tab_transformer=tab_transformer,
            )
        else:
            final_score = self._meta_learner(
                classical=classical,
                autoencoder=autoencoder,
                sequence=sequence,
                tab_transformer=tab_transformer,
            )

        model_scores = self._model_scores(
            classical=classical,
            autoencoder=autoencoder,
            sequence=sequence,
            tab_transformer=tab_transformer,
        )
        status = risk_status(final_score)
        tx_id = str(raw.get("tx_id") or raw.get("id") or uuid.uuid4())
        event_time = raw.get("live_timestamp") or datetime.fromtimestamp(
            float(features["timestamp"]), tz=timezone.utc
        ).isoformat()

        ts = None
        if self.model_artifact is not None and getattr(
            self.model_artifact, "shap_estimator", None
        ) is not None:
            ts = tree_shap_values(
                self.model_artifact.shap_estimator,
                features,
                self.model_artifact.feature_columns,
            )
        explanation = build_explanation(
            features, model_scores, final_score, tree_shap=ts
        )
        # Look up actual class from multiple possible column names
        actual_class = raw_for_features.get(
            "Class",
            raw_for_features.get(
                "actual_class",
                raw_for_features.get(
                    "isFraud",
                    raw_for_features.get("fraud_bool"),
                ),
            ),
        )
        if actual_class is None:
            actual_class = raw.get(
                "Class",
                raw.get(
                    "actual_class",
                    raw.get("isFraud", raw.get("fraud_bool")),
                ),
            )
        try:
            actual_class = int(float(actual_class)) if actual_class is not None else None
        except (TypeError, ValueError):
            actual_class = None

        amount_val = float(features.get("Amount", features.get("amount", 0.0)))

        record = {
            "tx_id": tx_id,
            "event_time": event_time,
            "amount": round(amount_val, 2),
            "fraud_score": round(final_score, 2),
            "risk_status": status,
            "actual_class": actual_class,
            "predicted_class": 1 if final_score >= self.alert_threshold else 0,
            "model_probability": (
                round(model_probability, 6) if model_probability is not None else None
            ),
            "model_scores": model_scores,
            "features": self._public_features(features),
            "shap_values": explanation,
            "is_alert": final_score >= self.alert_threshold,
            "scoring_context": {
                **self._manifest_base,
                "alert_threshold": self.alert_threshold,
                "record_scored_at": datetime.now(timezone.utc).isoformat(),
            },
        }

        fraud_flag = 1 if final_score >= self.alert_threshold else 0
        self.feature_state.update(
            float(features["timestamp"]), amount_val, fraud_flag
        )
        history.append(
            {
                "timestamp": float(features["timestamp"]),
                "amount": amount_val,
                "score": float(final_score),
            }
        )
        return record

    def _classical_track(self, features: dict[str, Any]) -> float:
        if self.dataset_type != "kaggle_cc":
            # Very simple heuristic for non-Kaggle data
            amt = float(features.get("amount", features.get("Amount", 0.0)))
            return clamp(sigmoid(amt / 1000.0 - 2.0) * 100)
            
        raw = (
            -1.35 * float(features.get("V14", 0.0))
            - 0.95 * float(features.get("V12", 0.0))
            - 0.80 * float(features.get("V17", 0.0))
            - 0.45 * float(features.get("V10", 0.0))
            + 0.35 * abs(float(features.get("V7", 0.0)))
            + 0.45 * float(features.get("V4", 0.0))
            + 0.70 * float(features.get("amount_zscore", 0.0))
            + 0.70 * float(features.get("time_bucket", 0.0))
            + 1.60 * float(features.get("rolling_fraud_rate", 0.0))
            - 2.55
        )
        return clamp(sigmoid(raw) * 100)

    def _autoencoder_track(self, features: dict[str, Any]) -> float:
        if self._torch_ae is not None and self._torch_ae.available:
            feature_cols = self.adapter.feature_columns() if self.adapter else []
            row = np.array(
                [float(features.get(c, 0.0) or 0.0) for c in feature_cols],
                dtype=np.float64,
            )
            if len(row) > 0:
                return clamp(float(self._torch_ae.score_0_100(row)))
                
        if self.model_artifact is not None:
            artifact_score = self.model_artifact.anomaly_score(features)
            if artifact_score is not None:
                return clamp(artifact_score)

        if self.dataset_type != "kaggle_cc":
            return 10.0

        selected = ("V14", "V12", "V17", "V10", "V7", "V3", "V16")
        reconstruction_error = sum(abs(float(features.get(name, 0.0))) for name in selected)
        reconstruction_error += max(float(features.get("amount_zscore", 0.0)), 0.0) * 1.25
        raw = reconstruction_error / 4.2 - 1.75
        return clamp(sigmoid(raw) * 100)

    def _sequence_track(
        self, features: dict[str, Any], history: deque[dict[str, float]]
    ) -> float:
        velocity_key = "tx_velocity" if "tx_velocity" in features else "velocity"
        velocity_val = float(features.get(velocity_key, 0.0))
        amt = float(features.get("Amount", features.get("amount", 0.0)))
        time_bucket = float(features.get("time_bucket", 0.0))
        
        if not history:
            base = 18.0 + min(velocity_val * 0.8, 12.0)
            return clamp(base)

        amounts = [item["amount"] for item in history]
        recent_scores = [item["score"] for item in history]
        avg_amount = mean(amounts) if amounts else 1.0
        amount_jump = amt / max(avg_amount, 1.0)
        high_recent = sum(1 for score in recent_scores[-5:] if score >= 50)
        velocity = min(velocity_val / 8.0, 2.5)

        raw = (
            0.65 * math.log1p(amount_jump)
            + 0.55 * high_recent
            + 0.50 * velocity
            + 0.45 * time_bucket
            - 1.55
        )
        return clamp(sigmoid(raw) * 100)

    def _tab_transformer_track(self, features: dict[str, Any]) -> float:
        if self.dataset_type != "kaggle_cc":
            return 15.0
            
        interaction_1 = max(-float(features.get("V14", 0.0)), 0.0) * max(
            -float(features.get("V12", 0.0)), 0.0
        )
        interaction_2 = max(float(features.get("V4", 0.0)), 0.0) * max(
            -float(features.get("V10", 0.0)), 0.0
        )
        interaction_3 = abs(float(features.get("V2", 0.0)) * float(features.get("V7", 0.0)))
        raw = (
            interaction_1 / 8.0
            + interaction_2 / 6.5
            + interaction_3 / 14.0
            + max(float(features.get("amount_zscore", 0.0)), 0.0) * 0.45
            + float(features.get("time_bucket", 0.0)) * 0.35
            - 1.45
        )
        return clamp(sigmoid(raw) * 100)

    def _meta_learner(
        self,
        classical: float,
        autoencoder: float,
        sequence: float,
        tab_transformer: float,
    ) -> float:
        scores = [classical, autoencoder, sequence, tab_transformer]
        agreement_bonus = 0.0
        if sum(score >= 60 for score in scores) >= 3:
            agreement_bonus = 9.0
        elif sum(score >= 50 for score in scores) >= 2:
            agreement_bonus = 5.0

        high_confidence_penalty = -4.0 if max(scores) < 35 else 0.0
        final = (
            0.42 * classical
            + 0.23 * autoencoder
            + 0.20 * sequence
            + 0.15 * tab_transformer
            + agreement_bonus
            + high_confidence_penalty
        )
        return clamp(final)

    def _trained_meta_learner(
        self,
        supervised: float,
        autoencoder: float,
        sequence: float,
        tab_transformer: float,
    ) -> float:
        if self._meta_model is not None:
            try:
                vec = np.array(
                    [
                        [
                            supervised / 100.0,
                            autoencoder / 100.0,
                            sequence / 100.0,
                            tab_transformer / 100.0,
                        ]
                    ],
                    dtype=np.float64,
                )
                p = float(self._meta_model.predict_proba(vec)[0, 1])
                return clamp(p * 100.0)
            except Exception:
                pass

        support = (autoencoder + sequence + tab_transformer) / 3.0
        support_adjustment = max(min((support - 50.0) * 0.08, 5.0), -5.0)

        if supervised < 45.0:
            return clamp(min(49.0, supervised + max(support_adjustment, 0.0)))
        if supervised < 50.0:
            return clamp(min(54.0, supervised + max(support_adjustment, 0.0)))

        final = 0.90 * supervised + 0.04 * autoencoder + 0.03 * sequence + 0.03 * tab_transformer
        return clamp(max(50.0, final))

    def _model_scores(
        self,
        classical: float,
        autoencoder: float,
        sequence: float,
        tab_transformer: float,
    ) -> dict[str, float]:
        if self.model_artifact is not None:
            model_key = self.model_artifact.selected_model.lower().replace(" ", "_")
            return {
                model_key: round(classical, 2),
                "normal_profile": round(autoencoder, 2),
                "sequence_context": round(sequence, 2),
                "feature_interaction": round(tab_transformer, 2),
            }
        return {
            "classical": round(classical, 2),
            "autoencoder": round(autoencoder, 2),
            "lstm_sequence": round(sequence, 2),
            "tab_transformer": round(tab_transformer, 2),
        }

    def _public_features(self, features: dict[str, Any]) -> dict[str, Any]:
        public = {
            key: round(value, 5)
            for key, value in features.items()
            if isinstance(value, (int, float))
        }
        public["pseudo_user_id"] = features["pseudo_user_id"]
        return public
