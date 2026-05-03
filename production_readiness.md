# Production-Readiness Analysis — Fraud Analyst

After auditing the repository, here is a prioritized breakdown of what is working well, what is fragile, and what to build next to make this system genuinely robust and production-grade.

**Living document:** `project_status.md` tracks day-to-day state; use this file for the **backlog and architecture gaps**. Update both when major items close.

---

## What is already solid

Before the gaps — credit where it is due. The system has good bones:

- **Scoring lineage** (`scoring_context`) on every transaction — many projects never touch this
- **Feature schema hashing** with drift detection between train-time and runtime
- **Temporal split option** (`--split time`) in training — reduces time-order leakage
- **Normal-profile stats fit on train only** — sound methodology
- **`/health`, `/ready`, `/version`** endpoints — container-orchestration-friendly
- **WAL mode + busy timeout** on SQLite — safer concurrent writes for a single file
- **Single-connection discipline** — all repository reads and writes acquire the same **re-entrant lock**, avoiding `sqlite3.InterfaceError` when the demo stream inserts while the API selects
- **Offline vs live metrics clearly labeled** — reduces review confusion
- **Docker Compose with optional Kafka profile** — clean separation
- **Stream resilience (partial):** demo stream loop logs errors and skips bad rows; source exhaustion recreates the iterator; WebSocket cleanup uses `finally` (see `backend/app/services/stream.py`, `backend/app/main.py`)
- **Multi-Domain Dataset Registry** — adapters standardize parsing across completely different features schemas (Kaggle CC vs. PaySim).
- **Temporal Train/Stream Isolation** — `prepare_datasets.py` structurally guarantees zero train-stream data leakage.
- **Tabbed multi-domain dashboard** — primary layout uses browser-style dataset tabs; each domain’s stream, metrics, and model stats are scoped in the API.

---

## Priority 1 — ML pipeline (highest impact)

These gaps directly affect detection quality.

### 1.1 Expand the model zoo

| What | Why | Status |
|------|-----|--------|
| Add **XGBoost** and **LightGBM** to `train.py` | Plan lists more classical models; XGB/LGBM often compete with or beat RF on tabular fraud. | **✅ Done** |
| Add **Isolation Forest** | Unsupervised anomaly baseline — novel fraud patterns. | **✅ Done** |
| Add **SVM** with `SGDClassifier(loss='hinge')` | Scales better than full `SVC` on ~280k rows; different decision boundary. | **✅ Done** |

### 1.2 Imbalance experiments (SMOTE / Tomek)

Plan §1.3 lists SMOTE, RandomUnderSampler, SMOTE+Tomek. Current code uses `class_weight` / sample weights — sound, but not the full experiment matrix.

| Approach | Notes | Status |
|----------|--------|--------|
| SMOTE | `imblearn.over_sampling.SMOTE` on training features | **✅ Done** |
| SMOTE + Tomek | `imblearn.combine.SMOTETomek` | **✅ Done** |
| Evaluate all | Train each model on each resampling strategy; pick best by **AUC-PR** | **✅ Done** |

### 1.3 Calibration

**Important:** The supervised track maps probabilities to 0–100 via `threshold_score` in `backend/app/ml/artifacts.py`. If probabilities are miscalibrated, the displayed scale is harder to interpret.

**Direction:** Wrap the champion estimator in `sklearn.calibration.CalibratedClassifierCV` (e.g. isotonic, small CV), fit on training data, persist the calibrated estimator as the artifact. (**✅ Done**)

### 1.4 Cross-validation (not only a single split)

A single 80/20 split can be lucky or unlucky.

**Direction:** Add **k-fold stratified CV** to report mean ± std **AUC-PR** in `model_stats.json`, while keeping one final fit for the serialized artifact (or refit on full train after CV for comparison only — document the choice).

---

## Priority 2 — Scoring and inference

### 2.1 Replace heuristic tracks with real models

| Track | Current | Production target |
|-------|---------|-------------------|
| **Classical** | Heuristic fallback when no artifact; trained model when present | **✅ Done** (Using calibrated champion) |
| **Autoencoder** | **✅ Done** (PyTorch AE) | Train a small AE (PyTorch/Keras), save weights, load at inference |
| **Sequence** | Velocity / history heuristic | LSTM or 1D-CNN on pseudo-user sequences |
| **TabTransformer** | Hand-crafted feature products | Real attention / FT-Transformer style model |

**Warning:** Heuristic tracks are fine for demos; claiming a full “heterogeneous ensemble” for a panel is easier when at least one deep track is a real trained model.

### 2.2 Real SHAP values

`backend/app/ml/explainability.py` uses structured weights for explanations when not using library SHAP.

**Direction:** When a tree-based artifact is loaded, optionally use `shap.TreeExplainer` for the supervised model; cache explainer at scorer init; add `shap` to `requirements-ml.txt`. (**✅ Done**)

### 2.3 Neural meta-learner

`_trained_meta_learner` in `backend/app/ml/scoring.py` is rule-based fusion today.

**Direction:** Train a small MLP or logistic stacker on the four track outputs → label or score; save next to the main artifact; version in `scoring_context`. (**✅ Done**)

---

## Priority 3 — API and backend hardening

### 3.1 Input validation

`POST /score` accepts a loose `dict`. Malformed payloads can fail inside `FraudScorer`.

**Direction:** Pydantic `TransactionPayload` with `Amount`, `Time`, `V1`–`V28`, optional `tx_id` / `Class`.

### 3.2 Rate limiting

**Direction:** `slowapi` or middleware token bucket on `/score` (and mutating routes) to protect SQLite and CPU.

### 3.3 Error handling and structured logging

- Stream loop: **improved** — try/except around score/save/broadcast; `StopIteration` recreates source; uses `logging`.
- **Next:** JSON logs (`python-json-logger`), request IDs, correlation with `tx_id`.

### 3.4 Graceful WebSocket shutdown

**Partial:** `finally` disconnects client; narrow exceptions logged at debug for reset errors.

### 3.5 API authentication

For real deployments: API key header on `/score`, `/stream/start`, `/stream/stop`; keep `/health`, `/ready`, `/version` open for probes.

**Environment:** `LOG_LEVEL` (default `INFO`) configures root logging after `configure_logging()` in app lifespan.

---

## Priority 4 — Data layer

### 4.1 SQLite → PostgreSQL

Abstract `FraudRepository`; add `PostgresRepository` (`asyncpg` / `psycopg`); select via `DATABASE_URL`.

### 4.2 Data retention

Add `max_retention_days` and periodic `DELETE` (or partition strategy in Postgres).

### 4.3 Migrations

Replace ad-hoc `ALTER TABLE` checks with **Alembic** or a versioned migration table.

---

## Priority 5 — Streaming and Kafka

### 5.1 Idempotent consumers

Kafka bridge: consider manual offset commit **after** successful processing; dedupe by `tx_id`.

### 5.2 Dead letter queue

On scoring failure, publish to `fraud_alerts_dlq` (or equivalent) with error metadata.

### 5.3 Consumer groups and scale

`group_id`, topic partitioning, multiple consumer instances for throughput.

---

## Priority 6 — Frontend

| Item | Direction |
|------|-----------|
| Threshold slider vs metrics | Ensure confusion matrix / PR views match backend threshold semantics |
| SHAP UI | Real contributions or library plot when backend sends Tree SHAP |
| ROC/PR curves | From stored predictions or `/model-stats` + dedicated curve endpoint |
| Resilience | API down banner, WebSocket reconnect with backoff, empty states |

---

## Priority 7 — Operational infrastructure

| Item | Direction |
|------|-----------|
| Structured logs | JSON format for ELK/Loki |
| Request ID | Middleware |
| Prometheus | `/metrics` for latency, counts, score histograms |
| Docker healthcheck | `curl -f http://localhost:8000/ready` |
| CI | unittest on push; ruff/mypy optional |
| Dependency pins | `pip-compile` / lockfile for reproducible builds |

---

## Prioritized roadmap (suggested)

| Phase | Items | Impact | Effort (indicative) |
|-------|-------|--------|---------------------|
| **Week 1** | XGBoost/LightGBM in training, real SHAP (optional flag), stream/logging (started), input validation | High | ~8 hrs |
| **Week 2** | Small autoencoder track, calibration, SMOTE experiments | High | ~12 hrs |
| **Week 3** | Sequence model, meta-learner, Kafka idempotency, retention | Medium | ~15 hrs |
| **Week 4** | CI, Postgres option, API auth, pins, frontend polish | Medium | ~10 hrs |
| **Stretch** | TabTransformer, GNN doc, LLM reports | Lower | ~20 hrs |

---

## Summary

The system has **strong architectural bones** — lineage, schema fingerprinting, temporal splits, and ops endpoints are ahead of typical coursework projects. Main gaps:

1. **Much of the “ensemble” is still heuristic** — a trained autoencoder or sequence model changes the story materially.
2. **Explainability is not always library SHAP** — TreeExplainer for the supervised model is a high-credibility upgrade.
3. **Observability is early** — logging exists; metrics/tracing and JSON logs are next.
4. **Data and Kafka paths** — retention, migrations, idempotent consumers for real throughput.

Closing the ML and validation gaps (1–2) plus operational polish (3–4) moves the project from **impressive demo** toward **defensible production architecture**.
