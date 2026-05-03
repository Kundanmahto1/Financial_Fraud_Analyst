from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - runtime dependency loads this in app mode.
    load_dotenv = None


def _truthy(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    project_root: Path
    database_path: Path
    database_url: str | None
    dataset_path: Path
    models_dir: Path
    demo_tx_per_second: float
    start_demo_stream: bool
    alert_threshold: float
    environment: str
    deployment_id: str
    api_version: str
    ready_requires_model: bool
    transaction_retention_days: int
    api_keys: frozenset[str]
    score_rate_limit: str
    cors_origins: tuple[str, ...]
    kafka_bootstrap_servers: str
    transactions_topic: str
    alerts_topic: str
    kafka_dlq_topic: str
    stream_source: str


def load_settings() -> Settings:
    detected_root = Path(__file__).resolve().parents[2]
    if load_dotenv is not None:
        load_dotenv(detected_root / ".env")
    project_root = Path(os.getenv("PROJECT_ROOT", detected_root)).resolve()
    data_dir = Path(os.getenv("FRAUD_DATA_DIR", project_root / "data")).resolve()
    models_dir = Path(os.getenv("FRAUD_MODELS_DIR", project_root / "models")).resolve()
    database_path = Path(
        os.getenv("FRAUD_DB_PATH", data_dir / "fraud_analyst.sqlite3")
    ).resolve()
    dataset_path = Path(
        os.getenv("CREDITCARD_CSV", data_dir / "creditcard.csv")
    ).resolve()
    if not dataset_path.exists() and (project_root / "creditcard.csv").exists():
        dataset_path = (project_root / "creditcard.csv").resolve()

    origins = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
    )
    db_url = os.getenv("DATABASE_URL", "").strip() or None
    api_key_raw = os.getenv("FRAUD_API_KEYS", "").strip()
    api_keys = frozenset(k.strip() for k in api_key_raw.split(",") if k.strip())

    return Settings(
        project_root=project_root,
        database_path=database_path,
        database_url=db_url,
        dataset_path=dataset_path,
        models_dir=models_dir,
        demo_tx_per_second=float(os.getenv("DEMO_TX_PER_SECOND", "2")),
        start_demo_stream=_truthy(os.getenv("START_DEMO_STREAM"), True),
        alert_threshold=float(os.getenv("ALERT_THRESHOLD", "50")),
        environment=os.getenv("ENVIRONMENT", "development").strip().lower(),
        deployment_id=os.getenv("DEPLOYMENT_ID", "local").strip() or "local",
        api_version=os.getenv("API_VERSION", "0.2.0").strip() or "0.2.0",
        ready_requires_model=_truthy(os.getenv("READY_REQUIRES_MODEL"), False),
        transaction_retention_days=int(os.getenv("TRANSACTION_RETENTION_DAYS", "0")),
        api_keys=api_keys,
        score_rate_limit=os.getenv("SCORE_RATE_LIMIT", "120/minute"),
        cors_origins=tuple(item.strip() for item in origins.split(",") if item.strip()),
        kafka_bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
        transactions_topic=os.getenv("TRANSACTIONS_TOPIC", "transactions"),
        alerts_topic=os.getenv("ALERTS_TOPIC", "fraud_alerts"),
        kafka_dlq_topic=os.getenv("KAFKA_DLQ_TOPIC", "fraud_alerts_dlq"),
        stream_source=os.getenv("STREAM_SOURCE", "auto").strip().lower(),
    )


settings = load_settings()
