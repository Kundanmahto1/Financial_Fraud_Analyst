from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def feature_schema_fingerprint(columns: list[str] | None = None) -> str:
    from app.ml.column_contract import MODEL_FEATURE_COLUMNS

    cols = columns if columns is not None else MODEL_FEATURE_COLUMNS
    payload = json.dumps(cols, separators=(",", ":"), sort_keys=False)
    return _sha256_bytes(payload.encode("utf-8"))


def artifact_file_fingerprint(models_dir: Path | None) -> str | None:
    if models_dir is None:
        return None
    path = models_dir / "fraud_model.joblib"
    if not path.exists():
        return None
    return hash_file(path)


def hash_file(path: Path, chunk_size: int = 1 << 20) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_model_stats(models_dir: Path | None) -> dict[str, Any] | None:
    if models_dir is None:
        return None
    path = models_dir / "model_stats.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def build_scoring_manifest(
    models_dir: Path | None,
    *,
    environment: str,
    deployment_id: str,
    api_version: str,
    selected_model_from_artifact: str | None = None,
    offline_probability_threshold: float | None = None,
) -> dict[str, Any]:
    """Static lineage attached to each score (computed at process start / scorer init)."""
    stats = load_model_stats(models_dir)
    artifact_hash = artifact_file_fingerprint(models_dir)
    trained_name = selected_model_from_artifact or (
        str(stats["selected_model"]) if stats and stats.get("selected_model") else None
    )
    manifest: dict[str, Any] = {
        "api_version": api_version,
        "environment": environment,
        "deployment_id": deployment_id,
        "feature_schema_hash": feature_schema_fingerprint(),
        "artifact_sha256": artifact_hash,
        "trained_model_name": trained_name,
        "offline_probability_threshold": offline_probability_threshold,
        "model_stats_present": stats is not None,
        "evaluation_note": (
            "Offline metrics in model_stats.json are holdout evaluation; "
            "live /metrics uses operational fraud_score and optional threshold."
        ),
    }
    if stats:
        manifest["offline_primary_metric"] = stats.get("primary_metric")
        manifest["offline_split_method"] = stats.get("split_method")
        manifest["training_completed_at"] = stats.get("training_completed_at")
        if stats.get("feature_schema_hash"):
            manifest["training_feature_schema_hash"] = stats["feature_schema_hash"]
            if manifest["feature_schema_hash"] != stats["feature_schema_hash"]:
                manifest["schema_drift_warning"] = (
                    "Runtime feature schema hash differs from training artifact; retrain."
                )
    manifest["manifest_built_at"] = datetime.now(timezone.utc).isoformat()
    return manifest
