# Model performance evaluation
_Exported on 5/3/2026 at 04:20:27 GMT+5:30 from Cursor (3.2.16)_

---

**User**


README.md
 this is what i am trying to build But my models do not seems to work well:
"Performance

2127 transactions scored
Alert Rate
1.1%
Recall
100%
Threshold

Precision and recall tradeoff
50
Precision
13%
Recall
100%
F1
23.1%
Confusion Matrix

2127 labeled transactions
TP
3
FP
20
FN
0
TN
2104
Model Benchmark

Primary metric: AUC-PR

Logistic Regression

    auc_pr : 0.7226
    f1 : 0.8247



is it good enough?"

---

**Cursor**

Reading your README and project context so we can interpret the metrics and give a direct answer.



Here’s a direct read on what you shared.

## What the numbers actually say

**Confusion matrix (2127 labeled):** 3 fraud (TP), 0 missed (FN), 20 false alerts (FP). So at this operating point you have **full recall on fraud** and **precision ≈ 13%** (3/23 alerts are fraud). That matches an **alert rate ≈ 1.1%**.

**“Is it good enough?”** depends on cost: if missing fraud is much worse than reviewing extra cases, **100% recall with a 1.1% alert rate** can be an acceptable *policy* choice even when precision is low. If analyst time or customer friction is expensive, **20 FPs per 3 TPs** may feel weak.

**Important caveat:** you only have **three** fraud cases in that window. With *N = 3* positives, **precision, recall, and F1 on that slice are very unstable** (one extra fraud or one fewer FP changes the story a lot). Treat that dashboard slice as a **snapshot**, not proof the model is “13% precision forever.”

## Why benchmark vs live looks different

**Logistic regression:** `auc_pr ≈ 0.72`, `f1 ≈ 0.82` in `model_stats` is almost certainly **not the same thing** as the live confusion matrix:

- Different **threshold** (your UI “50” tradeoff vs training optimal F1).
- Different **data** (train/val split vs replay/stream; synthetic vs `creditcard.csv`).
- Benchmark **F1** is often tuned on a validation set; **streaming** uses one fixed threshold and a tiny fraud count.

So the model is **not necessarily “broken”**; you may be comparing **offline tuned metrics** to **online operational metrics** at a recall-first threshold.

## Practical takeaways

| Aspect | Assessment |
|--------|------------|
| **AUC-PR ~0.72** | Reasonable for a simple baseline on imbalanced fraud; not amazing, not useless. |
| **Operational precision 13%** | Expected if you **maximize recall** on rare fraud; fix with threshold/cost tuning, not only “more model.” |
| **Tiny sample (3 frauds)** | Don’t over-interpret; evaluate on **more frauds** (full test set, longer replay, or stratified backtest). |

**Bottom line:** For a **demo / first system**, this is **plausible**. For **“good enough” in production**, you’d want **business-aligned thresholds** (cost of FN vs FP), **evaluation on enough fraud examples**, and clarity that **F1 0.82 in training** does not automatically transfer to **1.1% alert rate** on the stream without recalibration.

If you want to go deeper, the next useful step is to align evaluation: same dataset, same scoring pipeline, sweep thresholds, and plot precision–recall **on a holdout with hundreds of fraud rows** (or the full Kaggle test split), not only the live 2127-row window with 3 frauds.

---

**User**

as you may have seen in the readme and @fraud_detection_project_plan.mdwe are trying to build a production grade system, so think from the best possible  state

---

**Cursor**

Reading the project plan and scanning the codebase for gaps between the plan and a production-grade setup.



Your plan in `fraud_detection_project_plan.md` already points at the right **research bar** (ensemble, Kafka, SHAP, AUC-PR). For **production grade**, the gap is less “add one more model” and more **how decisions, evaluation, and operations are defined** so the system stays correct under change.

## 1. Separate three different “truths”

| Layer | What it is | Production rule |
|--------|------------|-------------------|
| **Offline evaluation** | Fixed holdout (ideally **time-based** split), frozen preprocessor + models | **Only place** you declare “model A beats B” and pick default thresholds. Primary: **AUC-PR**; also calibration and cost-sensitive metrics. |
| **Shadow / champion–challenger** | New model scores logged, **decisions** still from champion | Deploy upgrades without betting the business on dashboard metrics. |
| **Live dashboard metrics** | Running precision/recall on whatever is in the DB | Useful for **monitoring**, not for claiming model quality when positives are rare (e.g. 3 frauds in a window). |

A **13% precision / 100% recall** snapshot can be a **valid operating point** if the business optimizes for catching fraud and accepts review volume—but that choice should come from **offline cost curves + validation**, not from a tiny live slice.

## 2. Thresholds and scores (what “production” fixes)

Your plan’s 0–100 bands are good UX; production needs one level more:

- **Calibration**: map outputs to **approximate P(fraud)** (Platt / isotonic on a proper validation set) so “70” means something stable across retrains.
- **Policy**: pick thresholds by **cost** (FN vs FP vs block vs review queue) or constraints (“max N alerts per hour”), then **freeze** that policy in config; treat the UI slider as **simulation**, not the source of truth.
- **Multiple actions**: binary alert vs **queues** (auto-block, 3DS, manual review) from different thresholds—closer to real processors than a single cutoff.

## 3. Data and leakage (easy to get wrong on this dataset)

- Prefer **temporal split** (train on earlier time, test on later) so you don’t leak future behavior into past rows.
- **Same preprocessing** in training, batch replay, and Kafka path (same code or same artifact version)—your plan’s stream processor should **import** the training pipeline, not reimplement it.
- **Version everything**: `model_version`, `preprocessor_version`, `feature_schema_hash` on each scored transaction for audits and debugging.

## 4. Monitoring (what makes it “production” after launch)

- **Data drift**: input distributions (e.g. Amount, Time, PCA features), not only fraud rate.
- **Score drift**: sudden shift in alert rate or score histograms with stable inputs → broken deployment or attack.
- **Performance with delayed labels**: precision/recall on **labeled** traffic only, with clear delay (fraud labels often arrive late); don’t pretend same-day labels are complete.
- **SLOs**: scoring latency p99, Kafka lag, error rate; alert when breached.

## 5. Explainability and load

SHAP per alert is aligned with the plan; at scale, **async / sampled** SHAP or faster approximations for the firehose, full SHAP for the review queue—so you don’t blow latency budgets.

## 6. Stack choices from your plan

- **SQLite + demo stream**: fine for the project and local dev.
- **Production-shaped target**: **PostgreSQL** (or cloud equivalent), retention policy, backups, and **idempotent** ingestion (at-least-once Kafka + natural key dedupe) so retries don’t double-count alerts.

## 7. Direct answer in “best possible state” terms

- **AUC-PR ~0.72** on a rigorous offline benchmark is a **respectable baseline**, not “done.”
- **Live 13% precision with 100% recall** is not inherently “bad”—it’s an **extreme recall** policy—but it must be **chosen and validated offline**, and monitored with **enough positives** over time.
- For a **production-grade story** (and a strong panel narrative), emphasize: **time-split evaluation, calibration, versioned artifacts, champion–challenger, drift/latency monitoring, and threshold as policy—not as a slider.**

If you want this reflected **in the repo** next (not only in prose), the highest leverage steps are: document an **evaluation protocol** (split, metrics, threshold selection), add **artifact versioning** on scored rows, and wire **metrics** so “model-stats” and “live confusion matrix” are explicitly labeled as offline vs monitoring to avoid comparing unlike numbers.

---

**User**

build a project_status.md file and mention the current state and its performance and results, into it. also put the future decisions, we are making and why we are making what is the purpose and after making the changes we will update it into the md file so we can keep track of things properly.

---

**Cursor**

Gathering implementation details and any benchmark artifacts so `project_status.md` reflects the repo accurately.



Creating `project_status.md` with repository-backed benchmarks, implementation status, and a maintainable changelog.



Here’s what was added.

### Created: [`project_status.md`](d:\downloads\Fraud_Analyst\project_status.md)

It includes:

1. **How to maintain it** — when to edit, what to record, revision log rules.
2. **Last updated** — set to **2026-05-03** (from your session date).
3. **Current implementation state** — table covering backend, scorer/training, data, Kafka, frontend, and **plan vs code** (what’s still only in the plan).
4. **Performance / results**
   - **Offline**: full table from your repo’s [`models/model_stats.json`](d:\downloads\Fraud_Analyst\models\model_stats.json) (Random Forest selected, AUC-PR 0.8581, etc.) plus a short note on train vs live mismatch.
   - **Live**: your example dashboard numbers framed as a **non-authoritative snapshot** with the small-fraud-count caveat.
5. **Future decisions** — table with **purpose** (evaluation discipline, threshold policy, versioning, plan gaps, streaming, SHAP/latency).
6. **Revision log** — first entry for the initial doc.
7. **Related files** — pointers to README, plan, and `model_stats.json`.

When you ship changes, update **Last updated**, the relevant tables, and append a row to **Revision log**; adjust **Future decisions** by moving completed items out or marking them done inline.

---

**User**

perfect, so lets now make it production grade.

---

**Cursor**

Exploring the codebase to implement production-grade improvements: schema, configuration, artifact versioning, and evaluation hardening.



Implementing production hardening: scoring manifest & lineage, DB migration for `scoring_context`, enriched settings and health/version endpoints, training metadata (including optional time-based split), and updating tests and `project_status.md`.



Refactoring training to use train-only rows for the normal profile (avoid leakage) and adding time-based split plus metadata.



Extracting `MODEL_FEATURE_COLUMNS` into a numpy-free module so `FraudScorer` initializes when only lightweight deps are installed.



Here’s what was implemented to move the backend toward **production-style** behavior (lineage, readiness, clearer metrics, safer training).

### Lineage on every score
- Each `score()` result includes **`scoring_context`**: `api_version`, `environment`, `deployment_id`, `feature_schema_hash`, `artifact_sha256` (of `fraud_model.joblib` when present), trained model name, offline probability threshold, optional **schema drift** warning vs `model_stats.json`, `alert_threshold`, `record_scored_at`.
- **`/explain/{tx_id}`** returns `scoring_context` when stored.

### Persistence
- SQLite **`transactions.scoring_context`** (JSON), with **`ALTER TABLE` migration** for existing DBs.
- **`INSERT OR REPLACE`** still gives idempotent upserts by `tx_id`.

### API / ops
- **`GET /ready`**: DB ping; if **`READY_REQUIRES_MODEL=true`**, fails when no trained joblib.
- **`GET /version`**: full **`scoring_manifest`** snapshot (same base as embedded in each score).
- **`GET /health`**: adds env, deployment, API version, feature hash, artifact hash.
- **`GET /model-stats`**: when loaded from disk, adds **`evaluation_scope: offline_holdout`** and a short interpretation note.
- **`GET /metrics`**: adds **`metrics_scope`** + **`metrics_interpretation`** (live vs offline).

### Configuration (`backend/app/config.py`)
- `ENVIRONMENT`, `DEPLOYMENT_ID`, `API_VERSION`, `READY_REQUIRES_MODEL` (see `project_status.md` table).

### Training (`backend/app/ml/train.py`)
- **`--split stratified|time`**: temporal split sorts by `Time`, first 80% train / last 20% test.
- **Normal profile** for anomaly scaling uses **train-only** legit rows (fallback to global if empty).
- **`model_stats.json`** gains `split_method`, `feature_schema_hash`, `training_completed_at`.

### Structure
- **`backend/app/ml/column_contract.py`**: canonical **`MODEL_FEATURE_COLUMNS`** without importing numpy (so lightweight installs can still build manifests).
- **`backend/app/ops/scoring_manifest.py`**: manifest builder.
- **Kafka bridge** uses the same scorer settings as the API.

### Docs
- **`project_status.md`** updated with ops table, config env vars, revision log, and artifact-versioning status.

### Tests
- `python -m unittest discover backend/tests` passes for scoring tests in your environment (API tests still skip if FastAPI isn’t installed).

**Next steps you may want:** retrain so `models/model_stats.json` picks up the new metadata (`python -m app.ml.train --dataset data\creditcard.csv --output-dir models --split time`), and set `DEPLOYMENT_ID` / `ENVIRONMENT` in real deploys.

---

**User**

what models are we using? and why and which is better that should also be included into the status file

---

**Cursor**

Verifying the training and scoring code so we document models accurately.



Adding a concise "Models in use" section to `project_status.md` covering training benchmarks, the live ensemble, and which is better for which purpose.



Here’s the short answer, and it’s now captured in **`project_status.md`** under **“Models in use — what, why, and which is better”**.

### Training (what we actually train)
- **Logistic regression** — interpretable baseline; fast; `class_weight="balanced"` + scaling.
- **HistGradientBoosting** — nonlinear tabular model; uses balanced **sample weights**.
- **Random forest** — bagged trees; robust; `class_weight="balanced_subsample"`.

**Selection rule:** pick the champion by **highest AUC-PR** on the holdout split (right metric for rare fraud).

**On your current `models/model_stats.json`:** **Random forest is best** (AUC-PR **0.8581**), then HistGradientBoosting (**0.7305**), then logistic regression (**0.7226**). That RF is what gets saved in **`fraud_model.joblib`** and powers the **supervised** track when the artifact loads.

### Live API (what actually scores a transaction)
Not RF alone: **`FraudScorer`** fuses  
(1) **trained RF** (if joblib exists),  
(2) **normal-profile / anomaly-style** track (artifact stats or heuristics),  
(3) **sequence** heuristics (velocity + history),  
(4) **feature-interaction** heuristics.  

If there’s no joblib, the supervised path is **rule-based** so demos still run.

### “Which is better?”
- **Single trained model on the offline benchmark:** **Random forest** (today’s artifact).  
- **Interpretability / story for auditors:** **Logistic regression** can still be preferable even if AUC-PR is lower.  
- **What you operate in prod:** the **fused pipeline**, so live metrics won’t match the RF-only table row.

The status file also notes **plan-only** models (XGBoost, real autoencoder/LSTM/TabTransformer, etc.) that are **not** in `train.py` yet.

**Revision log** in `project_status.md` is updated for this addition.

---

**User**

we do plan to make better system so we will have to try and test different models and see which performs better and then only we can decide on what to use in prod\

---

**Cursor**

Updating `project_status.md` to document an experimentation workflow and a clear gate before promoting any model to production.



That approach is the right one for a serious system, and **`project_status.md` is updated** to match it.

### What changed in the doc

1. **Framing at the top of “Models in use”**  
   “Best / selected” now means **best among what we’ve run so far**, not a final production choice. Production will use whatever you **explicitly promote** after more experiments.

2. **Training subsection**  
   The script’s AUC-PR winner is described as a **development convenience** (serialized champion for demos/iteration), not an automatic prod decision.

3. **Random Forest wording**  
   It’s the **current experimental leader** on the committed `model_stats.json`, not “we ship RF forever.”

4. **New subsection: “Experimentation → production decision (planned workflow)”**  
   A small table for: **Experiment → Evaluate → Compare → Promote**, with reasons (fair comparison, time split, operating points, reproducible log, explicit promotion).

5. **“Future decisions”**  
   New row: **Production model commitment** — no implicit prod model; update the status file when the real prod champion is chosen.

6. **Performance section**  
   Copyedited so the RF artifact is **latest training output**, replaced when a new champion is trained **and** promoted.

7. **Revision log**  
   Entry added for this policy update.

When you finish a real model bake-off, add a dated line under **Revision log** (or a tiny “Prod champion” bullet) naming the model, split, and main metrics so the paper trail stays clear.

---

**User**

# Production-Readiness Analysis — Fraud Analyst

After auditing every file in the repository, here is a prioritized breakdown of what's working well, what's fragile, and what to build next to make this system genuinely robust and production-grade.

---

## What's Already Solid

Before the gaps — credit where it's due. The system has good bones:

- ✅ **Scoring lineage** (`scoring_context`) on every transaction — most student projects never touch this
- ✅ **Feature schema hashing** with drift detection between train-time and runtime
- ✅ **Temporal split option** (`--split time`) in training — avoids data leakage
- ✅ **Normal-profile stats fit on train only** — correct methodology
- ✅ **`/health`, `/ready`, `/version`** endpoints — container-orchestration-ready
- ✅ **WAL mode + busy timeout** on SQLite — handles concurrent writes safely
- ✅ **Offline vs live metrics clearly labeled** — prevents confusion at review time
- ✅ **Docker Compose with optional Kafka profile** — clean separation

---

## Priority 1 — ML Pipeline (Highest Impact)

These are the gaps that directly affect detection quality.

### 1.1 Expand the Model Zoo

| What | Why | Effort |
|------|-----|--------|
| Add **XGBoost** and **LightGBM** to `train.py` | Your plan promises 7 classical models; you ship 3. XGBoost/LightGBM typically beat RF on fraud. | ~1 hour |
| Add **Isolation Forest** | Unsupervised anomaly baseline — catches novel fraud patterns the supervised models miss. | ~30 min |
| Add **SVM** with `SGDClassifier(loss='hinge')` | Scales better than `SVC` on 280k rows; provides a different decision boundary. | ~30 min |

**Concrete change in [train.py](file:///d:/downloads/Fraud_Analyst/backend/app/ml/train.py):**
```python
# Add to the models dict (lines 109–133)
models["XGBoost"] = XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.08,
    scale_pos_weight=len(y_train[y_train==0]) / max(len(y_train[y_train==1]), 1),
    eval_metric="aucpr", random_state=42, n_jobs=-1,
)
models["LightGBM"] = LGBMClassifier(
    n_estimators=200, max_depth=8, learning_rate=0.08,
    is_unbalance=True, random_state=42, n_jobs=-1,
)
```

### 1.2 Imbalance Experiments (SMOTE / Tomek)

The plan §1.3 lists SMOTE, RandomUnderSampler, SMOTE+Tomek. Currently the code uses `class_weight="balanced"` — which is fine but not the full story.

| Approach | Add to `train.py` |
|----------|--------------------|
| SMOTE | `from imblearn.over_sampling import SMOTE; X_res, y_res = SMOTE().fit_resample(X_train, y_train)` |
| SMOTE + Tomek | `from imblearn.combine import SMOTETomek` |
| Evaluate all | Train each model on each resampling strategy, pick best by AUC-PR |

Add `imbalanced-learn>=0.12` to `requirements-ml.txt`.

### 1.3 Calibration

> [!IMPORTANT]
> Your Random Forest's best threshold is 0.62 but the dashboard maps probabilities to a 0–100 score through a piecewise linear function (`threshold_score`). If the underlying probabilities aren't calibrated, the 0–100 scale is misleading.

**Fix:** Add `CalibratedClassifierCV` to the training pipeline:
```python
from sklearn.calibration import CalibratedClassifierCV
calibrated = CalibratedClassifierCV(best_model, cv=3, method="isotonic")
calibrated.fit(x_train, y_train)
```
Then save the calibrated model as the artifact.

### 1.4 Cross-Validation (Not Just a Single Split)

Currently `train.py` does a single 80/20 split. One unlucky split can give misleading numbers.

**Fix:** Add 5-fold stratified CV alongside the single split to report mean ± std AUC-PR. Keep the single split for the final artifact, but log CV results in `model_stats.json`.

---

## Priority 2 — Scoring & Inference

### 2.1 Replace Heuristic Tracks with Real Models

This is the elephant in the room.

| Track | Current Implementation | Production Target |
|-------|----------------------|-------------------|
| **Classical** | Hardcoded linear combination of V14, V12, V17… ([scoring.py:168–181](file:///d:/downloads/Fraud_Analyst/backend/app/ml/scoring.py#L168-L181)) | Trained RF/XGBoost (already done when artifact present) ✅ |
| **Autoencoder** | Sum of absolute PCA values ([scoring.py:183–193](file:///d:/downloads/Fraud_Analyst/backend/app/ml/scoring.py#L183-L193)) | Train a real autoencoder (PyTorch/Keras), save weights, load at inference |
| **Sequence** | Rolling amount jumps + velocity heuristic ([scoring.py:195–216](file:///d:/downloads/Fraud_Analyst/backend/app/ml/scoring.py#L195-L216)) | LSTM or 1D-CNN on pseudo-user sequences |
| **TabTransformer** | Feature interaction products ([scoring.py:218–234](file:///d:/downloads/Fraud_Analyst/backend/app/ml/scoring.py#L218-L234)) | Actual attention-based model or FT-Transformer |

> [!WARNING]
> The heuristic fallbacks are fine for demos but **will not survive scrutiny from a panel or employer** claiming "heterogeneous ensemble." Shipping even a small autoencoder (a few Dense layers in PyTorch, ~50 lines) is dramatically more defensible.

### 2.2 Real SHAP Values

[explainability.py](file:///d:/downloads/Fraud_Analyst/backend/app/ml/explainability.py) uses hardcoded `FEATURE_WEIGHTS` to simulate SHAP. This is a presentation risk.

**Fix (when trained model is present):**
```python
import shap
explainer = shap.TreeExplainer(model)  # Works for RF, XGBoost, LightGBM
shap_values = explainer.shap_values(feature_vector)
```

Add `shap>=0.45` to `requirements-ml.txt`. Cache the explainer at scorer init. For latency, use `shap.TreeExplainer` (fast) not `KernelExplainer` (slow).

### 2.3 Neural Meta-Learner

The `_trained_meta_learner` ([scoring.py:261–277](file:///d:/downloads/Fraud_Analyst/backend/app/ml/scoring.py#L261-L277)) is a set of if/else rules, not a learned model. The plan calls for a "small Dense network" that fuses track scores.

**Fix:** Train a tiny 2-layer MLP (`sklearn.neural_network.MLPClassifier` or a 10-line PyTorch net) on the 4 track outputs → final score. Save alongside the main artifact.

---

## Priority 3 — API & Backend Hardening

### 3.1 Input Validation

[`/score` endpoint](file:///d:/downloads/Fraud_Analyst/backend/app/main.py#L215-L219) accepts `dict[str, Any]` with zero validation. A malformed payload crashes the scorer silently.

**Fix:** Add a Pydantic model:
```python
from pydantic import BaseModel, Field

class TransactionPayload(BaseModel):
    Amount: float = Field(ge=0)
    Time: float = Field(default=0.0)
    V1: float = 0.0
    # ... V2-V28
    tx_id: str | None = None
```

### 3.2 Rate Limiting

No rate limiting on any endpoint. A rogue client can flood `/score` and fill SQLite.

**Fix:** Add `slowapi` or a simple middleware with token-bucket limiting (e.g., 100 req/s on `/score`).

### 3.3 Error Handling & Structured Logging

- The stream loop ([stream.py:133–141](file:///d:/downloads/Fraud_Analyst/backend/app/services/stream.py#L133-L141)) has **no try/except** — a single bad row kills the stream permanently.
- No logging anywhere — `print()` is absent, `logging` is absent.

**Fix:**
```python
import logging
logger = logging.getLogger("fraud_analyst")

async def _run(self) -> None:
    while self._running:
        try:
            raw = next(self._source)
            result = self.scorer.score(raw)
            self.repository.save_result(result)
            await self.broadcaster.broadcast({"type": "transaction", "payload": result})
        except StopIteration:
            logger.warning("Stream source exhausted, restarting")
            self._source = self._make_source()
        except Exception:
            logger.exception("Error processing transaction, skipping")
        await asyncio.sleep(delay)
```

### 3.4 Graceful WebSocket Shutdown

The WebSocket handler ([main.py:236–243](file:///d:/downloads/Fraud_Analyst/backend/app/main.py#L236-L243)) only catches `WebSocketDisconnect`. Any other exception (e.g., `ConnectionResetError`) leaks the connection.

### 3.5 API Authentication

No auth at all — every endpoint is public. For production:
- Add API key auth via `fastapi.security.APIKeyHeader` for `/score`, `/stream/start`, `/stream/stop`
- Keep `/health`, `/ready`, `/version` public (for probes)

---

## Priority 4 — Data Layer

### 4.1 SQLite → PostgreSQL Path

SQLite is fine for dev/demos, but:
- No concurrent write scaling
- No backup/replication story
- `INSERT OR REPLACE` silently drops old data on tx_id collision

**Fix:** Abstract the repository behind an interface. Add a `PostgresRepository` implementation using `asyncpg` or `psycopg`. Switch via env var `DATABASE_URL`.

### 4.2 Data Retention Policy

There's no cleanup. The `transactions` table grows forever.

**Fix:** Add a `max_retention_days` setting and a periodic cleanup task:
```python
DELETE FROM transactions WHERE created_at < datetime('now', '-30 days')
```

### 4.3 Migration System

Currently using manual `ALTER TABLE` checks ([database.py:79–85](file:///d:/downloads/Fraud_Analyst/backend/app/database.py#L79-L85)). This doesn't scale.

**Fix:** Use `alembic` for schema migrations, or at minimum, a versioned migration table.

---

## Priority 5 — Streaming & Kafka

### 5.1 Idempotent Consumers

The Kafka consumer ([kafka_bridge.py:35–63](file:///d:/downloads/Fraud_Analyst/backend/app/services/kafka_bridge.py#L35-L63)) uses `enable_auto_commit=True` — if the process crashes after consuming but before saving, the transaction is lost.

**Fix:**
- Disable auto-commit
- Commit offset only after successful DB write
- Use `INSERT OR IGNORE` + tx_id as dedup key

### 5.2 Dead Letter Queue

When scoring fails (bad features, model error), the transaction is silently dropped.

**Fix:** Publish failed messages to a `fraud_alerts_dlq` topic with error metadata for later inspection.

### 5.3 Consumer Group & Scaling

Current consumer is single-threaded. For production throughput:
- Set `group_id` on the consumer
- Partition the `transactions` topic (e.g., 6 partitions)
- Run multiple consumer instances

---

## Priority 6 — Frontend

### 6.1 Missing Features from Plan

The dashboard plan (Phase 6) describes 5 tabs. Current [App.jsx](file:///d:/downloads/Fraud_Analyst/frontend/src/App.jsx) implements them, but several are thin:

| Feature | Status |
|---------|--------|
| **Threshold slider** (Tab 4) with live precision/recall tradeoff | Likely present but should recalculate confusion matrix in real-time |
| **SHAP force plot** (Tab 3) | Showing contributions list, not a real force plot visualization |
| **ROC / PR curve** (Tab 4) | Needs actual curve data from `/model-stats`, not just summary numbers |
| **PCA variance explained** (Tab 5) | Not computed |

### 6.2 Error States & Loading

The frontend likely doesn't handle:
- API down → show connection error banner
- WebSocket disconnect → auto-reconnect with backoff
- Empty state → "No transactions yet" instead of blank screen

---

## Priority 7 — Operational Infrastructure

### 7.1 Structured Logging & Observability

| What | Why |
|------|-----|
| **JSON structured logs** (`python-json-logger`) | Machine-parseable, filterable in ELK/Loki |
| **Request ID middleware** | Trace a single request across scorer → DB → WebSocket |
| **Prometheus `/metrics`** endpoint | Expose `fraud_score_histogram`, `scoring_latency_seconds`, `transactions_total` |

### 7.2 Health Check in Docker Compose

```yaml
api:
  healthcheck:
    test: ["CMD", "curl", "-f", "http://localhost:8000/ready"]
    interval: 10s
    timeout: 5s
    retries: 3
```

### 7.3 CI Pipeline

No CI exists. At minimum:
- Run `python -m unittest discover backend/tests` on every push
- Lint with `ruff` or `flake8`
- Type-check with `mypy --strict` (the code already uses type hints)

### 7.4 Pin Dependencies

`requirements.txt` has loose pins (`>=`). For reproducibility:
```
fastapi==0.115.6
uvicorn[standard]==0.34.0
```
Or use `pip-compile` / `uv lock` to generate a lockfile.

---

## Prioritized Roadmap

| Phase | Items | Impact | Effort |
|-------|-------|--------|--------|
| **Week 1** | XGBoost/LightGBM in training, real SHAP, error handling in stream loop, structured logging | High — ML quality + stability | ~8 hrs |
| **Week 2** | Autoencoder track (PyTorch), calibration, input validation, SMOTE experiments | High — closes biggest plan gaps | ~12 hrs |
| **Week 3** | LSTM/sequence model, neural meta-learner, Kafka idempotency, data retention | Medium — deep models + durability | ~15 hrs |
| **Week 4** | CI pipeline, PostgreSQL option, API auth, dependency pinning, frontend polish | Medium — operational maturity | ~10 hrs |
| **Stretch** | TabTransformer, GNN architecture doc, LLM investigation reports, PDF export | Lower — impressive but not blocking | ~20 hrs |

---

## Summary

The system has **strong architectural bones** — lineage tracking, schema fingerprinting, temporal splits, and container-ready ops endpoints put it well ahead of typical projects. The main gaps are:

1. **The "ensemble" is mostly heuristics** — shipping even one real deep model (autoencoder) changes the story fundamentally
2. **SHAP is simulated** — real `shap.TreeExplainer` is a one-hour fix that transforms credibility
3. **No error recovery in the stream loop** — one bad row kills everything
4. **No logging at all** — production systems need observability

Closing items 1–3 gets you from "impressive demo" to "defensible production architecture."


---

**Cursor**

Preserving the analysis in the repo and applying high-impact fixes: resilient stream loop and basic structured logging.



Adding `production_readiness.md` (canonical audit), linking it from `project_status.md`, and implementing resilient streaming plus basic logging and safer WebSocket cleanup.



Here’s what I did with your production-readiness write-up:

### 1. **`production_readiness.md` (repo root)**  
Your audit is stored there as the **canonical backlog**: priorities 1–7, roadmap table, and summary. I adjusted a few things so it stays accurate and maintainable:

- Paths point at this repo (`backend/...`) instead of `file:///...`.
- Callouts use plain **Important** / **Warning** (broader Markdown support).
- **“What’s already solid”** now mentions **stream + WebSocket** improvements (below).
- **§3.3** notes stream/logging is **partially** addressed.
- **§3.4** notes WebSocket **`finally`** cleanup.
- **`LOG_LEVEL`** is documented in the ops section.

### 2. **Code changes (from your Priority 3.3 / 3.4)**  
- **`backend/app/logging_setup.py`** — `configure_logging()`; level from **`LOG_LEVEL`** (default `INFO`).  
- **`backend/app/main.py`** — calls `configure_logging()` in lifespan; WebSocket handler uses **`finally: broadcaster.disconnect(...)`** and catches **`ConnectionResetError` / `OSError`** (with debug log).  
- **`backend/app/services/stream.py`** — wraps **score → DB → broadcast** in **`try/except`** with **`logger.exception`** so one bad row does not kill the loop; on **`StopIteration`** logs a warning and **recreates** the source via `_make_source()`.

### 3. **`project_status.md`**  
- Links the backlog to **`production_readiness.md`**.  
- Adds **`LOG_LEVEL`** to the config table.  
- **Revision log** entry for the doc + stream/logging/WebSocket work.

---

Your analysis is now **actionable in-repo**: use **`production_readiness.md`** for the full prioritized list, and **`project_status.md`** for what’s done vs next. The next highest-impact *code* items from your doc are still **model zoo + calibration + real SHAP + Pydantic `/score`** — say if you want those implemented next and in which order.

---

**User**

yes implement them all

---

**Cursor**

Implementing the production-readiness backlog systematically: exploring the codebase, then applying changes in logical batches.



Implementing in batches: creating core training helpers, autoencoder, expanded training pipeline, then scoring, API, repository, Kafka, CI, and frontend updates.



Rewriting `train.py` and updating related modules.



Adding schemas, extending config, updating main (rate limits, API key, Prometheus), repository factory, PostgreSQL backend, retention, Kafka improvements, requirements, CI, and frontend WebSocket reconnect.



---

**User**

use uv to fix dependecies issues

