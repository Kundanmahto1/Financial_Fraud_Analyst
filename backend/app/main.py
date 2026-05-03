import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.responses import Response

from app.config import settings
from app.logging_setup import configure_logging
from app.repository_factory import get_repository
from app.schemas import TransactionPayload
from app.services.broadcaster import ConnectionManager
from app.services.domain_manager import DomainManager


repository = get_repository(settings)
broadcaster = ConnectionManager()
domain_manager = DomainManager(repository, broadcaster)

limiter = Limiter(key_func=get_remote_address)
logger = logging.getLogger("fraud_analyst.api")
SCORE_COUNTER = Counter("fraud_analyst_score_requests_total", "POST /score invocations")


def _require_api_key(request: Request) -> None:
    if not settings.api_keys:
        return
    if request.headers.get("X-API-Key") not in settings.api_keys:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _domain_source_summary(domain: str) -> dict[str, Any]:
    domain_dir = settings.project_root / "data" / "domains" / domain
    stream_path = domain_dir / "stream.csv"
    meta_path = domain_dir / "split_meta.json"
    summary: dict[str, Any] = {
        "source_type": "stream_csv",
        "source_path": str(stream_path),
        "available": stream_path.exists(),
        "total": 0,
        "fraud": 0,
        "fraud_rate": 0.0,
    }
    if not meta_path.exists():
        return summary
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return summary
    stream_rows = int(meta.get("stream_rows", 0) or 0)
    stream_fraud = int(meta.get("stream_fraud", 0) or 0)
    summary.update(
        {
            "total": stream_rows,
            "fraud": stream_fraud,
            "fraud_rate": float(meta.get("stream_fraud_rate", 0.0) or 0.0),
            "train_rows": int(meta.get("train_rows", 0) or 0),
            "train_fraud": int(meta.get("train_fraud", 0) or 0),
            "train_fraud_rate": float(meta.get("train_fraud_rate", 0.0) or 0.0),
            "stream_duration": meta.get("stream_duration", ""),
            "temporal_split_point": meta.get("temporal_split_point", ""),
        }
    )
    return summary


def _domain_eda_summary(domain: str) -> dict[str, Any]:
    try:
        ctx = domain_manager.get_context(domain)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    meta_path = settings.project_root / "data" / "domains" / domain / "split_meta.json"
    meta: dict[str, Any] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}

    train_rows = int(meta.get("train_rows", 0) or 0)
    stream_rows = int(meta.get("stream_rows", 0) or 0)
    train_fraud = int(meta.get("train_fraud", 0) or 0)
    stream_fraud = int(meta.get("stream_fraud", 0) or 0)
    rows = train_rows + stream_rows
    fraud_rows = train_fraud + stream_fraud
    feature_columns = list(meta.get("feature_columns", []) or [])

    return {
        "dataset": ctx.scorer.adapter.display_name if ctx.scorer.adapter else domain,
        "description": ctx.scorer.adapter.description if ctx.scorer.adapter else "",
        "rows": rows,
        "fraud_rows": fraud_rows,
        "fraud_rate": round(fraud_rows / max(rows, 1), 6),
        "train_rows": train_rows,
        "stream_rows": stream_rows,
        "stream_fraud_rows": stream_fraud,
        "stream_fraud_rate": float(meta.get("stream_fraud_rate", 0.0) or 0.0),
        "temporal_split_point": meta.get("temporal_split_point", ""),
        "stream_duration": meta.get("stream_duration", ""),
        "feature_schema_hash": meta.get("feature_schema_hash", ""),
        "feature_columns": feature_columns,
        "high_signal_features": feature_columns[:24],
        "notes": [
            "Prepared with a temporal train/stream split.",
            "Live dashboard metrics are computed from stored stream predictions.",
            "Offline model benchmarks come from the model_stats artifact for this domain.",
        ],
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    repository.init_db()
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    if not settings.database_url:
        settings.database_path.parent.mkdir(parents=True, exist_ok=True)
    retention_task: asyncio.Task | None = None
    if settings.transaction_retention_days > 0:

        async def _retention() -> None:
            await asyncio.sleep(30)
            while True:
                try:
                    repository.purge_old_transactions(settings.transaction_retention_days)
                except Exception:
                    logger.exception("transaction_retention_failed")
                await asyncio.sleep(86_400)

        retention_task = asyncio.create_task(_retention())
    domain_manager.init_domains()
    if settings.start_demo_stream:
        await domain_manager.start_all()
    yield
    if retention_task:
        retention_task.cancel()
        try:
            await retention_task
        except asyncio.CancelledError:
            pass
    await domain_manager.stop_all()
    repository.close()


app = FastAPI(
    title="Fraud Analyst API",
    description="Real-time multi-domain fraud detection backend.",
    version=settings.api_version,
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins) or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Core endpoints
# ---------------------------------------------------------------------------

@app.get("/")
def root() -> dict[str, Any]:
    return {
        "name": "Fraud Analyst API",
        "status": "online",
        "docs": "/docs",
        "domains": list(domain_manager.domains.keys()),
    }


@app.get("/health")
def health() -> dict[str, Any]:
    domains_health = {}
    for key, ctx in domain_manager.domains.items():
        domains_health[key] = {
            "stream_running": ctx.stream_manager.running,
            "model_loaded": ctx.scorer.model_artifact is not None,
        }
    return {
        "ok": True,
        "database_backend": "postgresql" if settings.database_url else "sqlite",
        "database": str(settings.database_path),
        "environment": settings.environment,
        "deployment_id": settings.deployment_id,
        "api_version": settings.api_version,
        "api_key_required": bool(settings.api_keys),
        "domains": domains_health,
    }


@app.get("/ready")
def ready() -> dict[str, Any]:
    """Readiness: database reachable and optional trained model per policy."""
    try:
        repository.ping()
    except Exception as exc:  # pragma: no cover - defensive
        return {"ready": False, "reason": "database_unavailable", "detail": str(exc)}
    if settings.ready_requires_model:
        has_model = any(ctx.scorer.model_artifact is not None for ctx in domain_manager.domains.values())
        if not has_model:
            return {"ready": False, "reason": "model_required_but_missing"}
    return {"ready": True}


@app.get("/version")
def version_info() -> dict[str, Any]:
    return {
        "api_version": settings.api_version,
        "environment": settings.environment,
        "deployment_id": settings.deployment_id,
        "domains": list(domain_manager.domains.keys()),
    }


@app.get("/prometheus")
def prometheus_metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------------------
# Domain registry
# ---------------------------------------------------------------------------

@app.get("/domains", tags=["Core"])
def list_domains() -> dict[str, Any]:
    return {
        "domains": [
            {
                "id": key,
                "name": ctx.scorer.adapter.display_name if ctx.scorer.adapter else key,
                "description": ctx.scorer.adapter.description if ctx.scorer.adapter else "",
                "stream_status": ctx.stream_manager.status(),
                "stream_available": ctx.stream_manager.dataset_path.exists(),
            }
            for key, ctx in domain_manager.domains.items()
        ]
    }


@app.get("/domains/{domain}/status", tags=["Core"])
def get_domain_status(domain: str) -> dict[str, str]:
    try:
        ctx = domain_manager.get_context(domain)
        return {"status": ctx.stream_manager.status()}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


# ---------------------------------------------------------------------------
# Domain stream control
# ---------------------------------------------------------------------------

@app.post("/domains/{domain}/stream/start", tags=["Demo"])
async def start_domain_stream(domain: str) -> dict[str, str]:
    try:
        ctx = domain_manager.get_context(domain)
        if ctx.stream_manager.running:
            raise HTTPException(status_code=400, detail="Stream already running")
        await ctx.stream_manager.start()
        return {"status": "started"}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/domains/{domain}/stream/stop", tags=["Demo"])
async def stop_domain_stream(domain: str) -> dict[str, str]:
    try:
        ctx = domain_manager.get_context(domain)
        if not ctx.stream_manager.running:
            raise HTTPException(status_code=400, detail="Stream already stopped")
        await ctx.stream_manager.stop()
        return {"status": "stopped"}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


# Backward-compatible legacy endpoints
@app.post("/stream/start", tags=["Demo"], deprecated=True)
async def start_stream_legacy() -> dict[str, str]:
    return await start_domain_stream("kaggle_cc")


@app.post("/stream/stop", tags=["Demo"], deprecated=True)
async def stop_stream_legacy() -> dict[str, str]:
    return await stop_domain_stream("kaggle_cc")


@app.get("/status", tags=["Core"], deprecated=True)
def get_status_legacy() -> dict[str, str]:
    return get_domain_status("kaggle_cc")


# ---------------------------------------------------------------------------
# Domain-scoped data endpoints  (path-based, per implementation plan)
# ---------------------------------------------------------------------------

@app.get("/domains/{domain}/transactions", tags=["Analytics"])
def domain_transactions(
    domain: str,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    status: str | None = Query(None),
) -> dict[str, Any]:
    return {"transactions": repository.list_transactions(limit=limit, offset=offset, status=status, domain=domain)}


@app.get("/domains/{domain}/alerts", tags=["Analytics"])
def domain_alerts(
    domain: str,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    return {"alerts": repository.list_alerts(limit=limit, offset=offset, domain=domain)}


@app.get("/domains/{domain}/metrics", tags=["Analytics"])
def domain_metrics(
    domain: str,
    threshold: float = Query(settings.alert_threshold, ge=0, le=100),
) -> dict[str, Any]:
    return repository.metrics(threshold=threshold, domain=domain)


@app.get("/domains/{domain}/analytics", tags=["Analytics"])
def domain_analytics(domain: str) -> dict[str, Any]:
    payload = repository.analytics(domain=domain)
    payload["source_summary"] = _domain_source_summary(domain)
    return payload


@app.get("/domains/{domain}/model-stats", tags=["Model"])
def domain_model_stats(domain: str) -> dict[str, Any]:
    stats_path = settings.models_dir / domain / "model_stats.json"
    if stats_path.exists():
        payload: dict[str, Any] = json.loads(stats_path.read_text(encoding="utf-8"))
        payload["evaluation_scope"] = "offline_holdout"
        payload["evaluation_note"] = (
            "Metrics are from the training script on a held-out split; "
            "compare to /metrics only with clear understanding of score scale differences."
        )
        return payload
    return {"error": "No model artifact loaded."}


# Legacy query-param endpoints (backward compatible)
@app.get("/transactions", tags=["Analytics"], deprecated=True)
def transactions(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    status: str | None = Query(None),
    domain: str = Query("kaggle_cc"),
) -> list[dict[str, Any]]:
    return repository.list_transactions(limit=limit, offset=offset, status=status, domain=domain)


@app.get("/alerts", tags=["Analytics"], deprecated=True)
def alerts(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    domain: str = Query("kaggle_cc"),
) -> list[dict[str, Any]]:
    return repository.list_alerts(limit=limit, offset=offset, domain=domain)


@app.get("/metrics", tags=["Analytics"], deprecated=True)
def metrics(
    threshold: float = Query(settings.alert_threshold, ge=0, le=100),
    domain: str = Query("kaggle_cc"),
) -> dict[str, Any]:
    return repository.metrics(threshold=threshold, domain=domain)


@app.get("/analytics", tags=["Analytics"], deprecated=True)
def analytics(domain: str = Query("kaggle_cc")) -> dict[str, Any]:
    return domain_analytics(domain)


@app.get("/model-stats", tags=["Model"], deprecated=True)
def model_stats(domain: str = Query("kaggle_cc")) -> dict[str, Any]:
    return domain_model_stats(domain)


@app.get("/stream/source", deprecated=True)
def stream_source(domain: str = Query("kaggle_cc")) -> dict[str, Any]:
    try:
        ctx = domain_manager.get_context(domain)
        return {
            "source": settings.stream_source,
            "dataset_path": str(ctx.stream_manager.dataset_path),
            "dataset_loaded": ctx.stream_manager.dataset_path.exists(),
            "generated_transactions": repository.generated_count(),
            "trained_model_loaded": ctx.scorer.model_artifact is not None,
        }
    except ValueError:
        return {"error": "Domain not found"}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

@app.post("/score", tags=["Scoring"])
@limiter.limit(settings.score_rate_limit)
def score_transaction(
    request: Request,
    payload: Annotated[TransactionPayload, Body()],
    domain: str = Query("kaggle_cc"),
) -> dict[str, Any]:
    _require_api_key(request)
    SCORE_COUNTER.inc()
    try:
        ctx = domain_manager.get_context(domain)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Unknown domain: {domain}")
    result = ctx.scorer.score(payload.to_scorer_dict())
    repository.save_result(result)
    return result


# ---------------------------------------------------------------------------
# Other endpoints
# ---------------------------------------------------------------------------

@app.get("/domains/{domain}/eda-insights")
def domain_eda_insights(domain: str) -> dict[str, Any]:
    return _domain_eda_summary(domain)


@app.get("/eda-insights", deprecated=True)
def eda_insights(domain: str = Query("kaggle_cc")) -> dict[str, Any]:
    return _domain_eda_summary(domain)


@app.get("/explain/{tx_id}")
def explain(tx_id: str) -> dict[str, Any]:
    record = repository.get_transaction(tx_id)
    if not record:
        raise HTTPException(status_code=404, detail="Transaction not found")
    return {
        "tx_id": tx_id,
        "fraud_score": record["fraud_score"],
        "risk_status": record["risk_status"],
        "model_scores": record["model_scores"],
        "features": record["features"],
        "explanation": record["shap_values"],
        "scoring_context": record.get("scoring_context", {}),
    }


@app.websocket("/ws/live")
async def live_stream(websocket: WebSocket) -> None:
    await broadcaster.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    except (ConnectionResetError, OSError) as exc:
        logger.debug("WebSocket closed: %s", exc)
    finally:
        broadcaster.disconnect(websocket)
