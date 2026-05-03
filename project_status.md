# Project status — Fraud Analyst

This file is the **single running log** of where the system is, how it is performing, and what we decided to do next. After each meaningful change (ML, API, streaming, or evaluation), update the **Current state**, **Results**, and **Revision log** sections so the team and reviewers can follow progress without digging through chat or commits.

---

## How to maintain this document

1. **When you merge or finish a chunk of work**, edit this file in the same PR or immediately after.
2. **Bump “Last updated”** to the calendar date of the edit.
3. **Results**: Prefer numbers from **reproducible artifacts** (`models/model_stats.json`, test runs) and label **live dashboard** numbers with the time window and threshold.
4. **Decisions**: Record **what** we chose, **why**, and **what success looks like** after the change.
5. **Revision log**: Add a short dated entry (one paragraph or bullet list) pointing to what changed.

---

## Last updated

2026-05-03 (dataset tabs, SQLite concurrency, live metrics / threshold UX, IEEE-CIS manual prep)

---

## Vision (unchanged)

Real-time credit card fraud detection: stream → scoring → storage → dashboard, with explainability and room to grow toward Kafka-backed, production-style operations. Full architectural intent is documented in `fraud_detection_project_plan.md` and `README.md`.

---

## Current implementation state (high level)

| Area | Status | Notes |
|------|--------|--------|
| Backend (FastAPI) | **Active** | REST, WebSocket live feed, SQLite persistence. `FraudRepository` serializes DB access with an `RLock` (stream thread + API). Orchestrates multiple streams via `DomainManager`. |
| Scoring / ensemble | **Active** | Uses abstract `DatasetAdapter` to parse domain-specific features. Multiple `FraudScorer` instances route predictions using isolated domain models. |
| Training pipeline | **Active** | Parameterized `--dataset-type` supports domain-specific isolated training pipelines. Automatically handles class imbalance and memory limits for large sets. |
| Dataset | **Four domains** | Registry adapters for Kaggle CC, PaySim, IEEE-CIS, BAF. Temporal `train.csv` / `stream.csv` per domain. IEEE-CIS: use Kaggle download **or** `--raw-path` to an extracted `ieee-fraud-detection` folder. |
| Kafka | **Optional** | Bridge for produce/consume; core app runs without it. |
| Frontend dashboard | **Active** | Main view uses browser-style dataset tabs. Per-domain **suggested score threshold** (from API) is applied once per tab visit after enough rows exist, so alert rate / recall are usable; **Performance** still controls the slider. |
| Plan vs code (gaps) | **Mostly complete** | BAF and IEEE-CIS ingestion/training can be done locally. Kaggle-only download remains optional if raw files are placed manually. |
| **Production operations (incremental)** | **Active** | `DomainManager` tracks status and coordinates streaming per dataset. Models and metrics are isolated per domain. Scoring lineage includes domain context. |

### Configuration (environment)

| Variable | Default | Purpose |
|----------|---------|---------|
| `ENVIRONMENT` | `development` | Logical deploy name (`staging`, `production`, …). |
| `DEPLOYMENT_ID` | `local` | Instance/release id for lineage in `scoring_context`. |
| `API_VERSION` | `0.2.0` | Reported API / OpenAPI version. |
| `READY_REQUIRES_MODEL` | unset/false | If true, **`/ready`** fails when `fraud_model.joblib` is missing. |
| `ALERT_THRESHOLD` | `50` | Operational alert cutoff on 0–100 `fraud_score`. |
| `LOG_LEVEL` | `INFO` | Python logging level for `fraud_analyst.*` loggers (`backend/app/logging_setup.py`). |

---

## Models in use — what, why, and which is “better”

**Important:** Anything written here as “selected” or “best” means **best among models we have trained and benchmarked so far** in this repo. We **plan to try more models and setups**; **production** will use whatever we **explicitly promote** after broader experiments—not automatically “whatever `train.py` last wrote.”

### Offline training (`backend/app/ml/train.py`)

All candidates are trained on the **same split** (default stratified 80/20; optional `--split time`). The script **picks a default serialized champion** by **highest AUC-PR** on the holdout set (appropriate for rare fraud). That choice is a **convenience for development and demos** until we finish the wider model comparison below. Each model gets an **F1-optimal probability threshold** on that holdout for reporting—not the same as the live 0–100 alert slider.

| Model | Why we use it | What it does here |
|--------|----------------|-------------------|
| **Logistic Regression** | Strong **interpretable baseline**; fast; stable with `class_weight="balanced"` and scaled inputs. | Linear decision boundary on engineered features; good sanity check for whether fraud is roughly linearly separable. |
| **HistGradientBoosting** | **Nonlinear** tabular model without pulling in XGBoost/LightGBM yet; supports **sample weights** for imbalance. | Sequential tree boosting; often bridges LR and forest on tricky interactions. |
| **Random Forest** | **Robust** to noise and outliers; handles mixed feature scales well with `class_weight="balanced_subsample"`. | Bagged trees; typically strong on this PCA-heavy, imbalanced dataset. |

**Which is better on the current committed artifact (`models/model_stats.json`)?**

By **AUC-PR** (the script’s ranking rule), the order today is:

1. **Random Forest** — **current experimental leader** (0.8581) → serialized in `fraud_model.joblib` and drives the **supervised** track when the artifact loads.
2. **HistGradientBoosting** — second (0.7305).
3. **Logistic Regression** — third (0.7226).

**Caveats:** This is **not** a final “we ship RF to prod forever” decision. “Better” is **for this dataset and split**. Retraining, `--split time`, new features, or **new model families** can reorder results. **AUC-PR** measures ranking quality; operations still need **threshold / cost** tuning. LR can win on **auditability** or **latency** even when RF wins offline.

### Experimentation → production decision (planned workflow)

We intend to **expand the model zoo** (see master plan), **run comparable evaluations**, and **only then** lock what runs in a real deployment.

| Phase | What we do | Purpose |
|--------|------------|---------|
| **Experiment** | Add/train candidates (classical +, later, deep); same features or document diffs; log hyperparameters. | Find stronger signal under **fair** comparison. |
| **Evaluate** | Hold **AUC-PR** as primary; add **time-based split** for realism; track precision/recall at **business-relevant** operating points (not only max F1). | Reduce “lucky split” and pick models that generalize in time. |
| **Compare** | Keep a table (in this file + `model_stats.json` or a dedicated experiment log) of runs: date, split, model, metrics, notes. | Reproducibility and panel/report evidence. |
| **Promote** | **Production champion** = explicit team decision: meets metric **and** latency/interpretability constraints; bump artifact + `DEPLOYMENT_ID` / docs. | Avoid silent drift from “last train won.” |

Until that promotion step, treat **`fraud_model.joblib` as the latest experiment artifact**, not necessarily the long-term prod model.

### Live scoring (`backend/app/ml/scoring.py`)

At inference, the API does **not** expose a raw RF score alone. It runs a small **ensemble**:

| Track | Trained? | Purpose |
|--------|----------|---------|
| **Supervised** (Random Forest when artifact present) | Yes | Learned fraud vs legit from labels; main discriminative signal. |
| **Normal-profile / “autoencoder-style”** | Partially | Uses **normal statistics from the training artifact** (z-scores vs legit) when available; otherwise a **heuristic** deviation score. Catches “unlike normal” patterns. |
| **Sequence** | No (heuristic) | Velocity and **recent history** per pseudo-user; proxy for sequential fraud (until a real LSTM is added). |
| **Feature-interaction** | No (heuristic) | Hand-built interactions on key PCA dimensions; proxy for richer cross-feature effects (until TabTransformer / deep model). |

When **no** `fraud_model.joblib` is loaded, the **supervised** path falls back to a **rule-based classical score** (still 0–100), and the other three tracks stay heuristic—enough for demos without ML deps.

**Which is better in production terms?** The **deployed** score is the **fusion** (`_trained_meta_learner` or `_meta_learner`), so the “best model” is **the pipeline**, not RF alone. Offline, **RF is the best *single* trained classifier** we benchmark today; **live**, the extra tracks add **diversity** (anomaly + sequence + interactions) at the cost of not matching the offline RF metrics one-to-one.

### Planned but not in this repo yet

`fraud_detection_project_plan.md` calls for **XGBoost, LightGBM, SVM, KNN, Isolation Forest**, real **autoencoder / LSTM / TabTransformer**, and a **learned meta-learner**. Those are **roadmap**, not current `train.py` / `FraudScorer` implementations.

---

## Performance and results

### Offline benchmarks (frozen artifact: `models/model_stats.json`)

These numbers come from the **current training script** (default **stratified** 80/20, `random_state=42`). For **temporal** evaluation closer to production, retrain with `--split time`. Engineered columns match `app.ml.column_contract`. Primary selection metric **AUC-PR**. Threshold per model is **F1-optimal** on the test split (precision–recall curve), not the dashboard slider.

**Note:** Committed `models/model_stats.json` may predate new fields (`split_method`, `feature_schema_hash`, …). **Retrain** to refresh; runtime still computes `feature_schema_hash` and can warn on schema drift when stats disagree.

**Dataset profile (training run):**

| Metric | Value |
|--------|--------|
| Rows | 284,807 |
| Fraud rows | 492 |
| Fraud rate | ~0.173% |
| Primary metric | AUC-PR |

**Model benchmark (sorted by AUC-PR as in file):**  
*(Same table as **Models in use**; duplicated here for numeric convenience.)*

| Model | AUC-PR | AUC-ROC | F1 @ chosen threshold | Precision | Recall | Threshold (prob space) |
|-------|--------|---------|------------------------|-----------|--------|-------------------------|
| **Random Forest** (selected) | **0.8581** | 0.979 | 0.8352 | 0.9048 | 0.7755 | 0.62059 |
| HistGradientBoosting | 0.7305 | 0.9678 | 0.8211 | 0.8478 | 0.7959 | 0.97065 |
| Logistic Regression | 0.7226 | 0.9726 | 0.8247 | 0.8333 | 0.8163 | 1.0 |

**Artifact currently wired for live scoring:** Random Forest (above) as **latest training run output**, plus the non-trained tracks in `selected_models`. Replace when a new champion is trained **and** promoted per **Experimentation → production**.

*Interpretation:* Offline, **Random Forest** leads the **current** three-way benchmark and is serialized. **Live** precision/recall will **not** match this table because the deployed score is a **blend** of the supervised and heuristic tracks, and the UI uses a **0–100 alert threshold** (e.g. 50), not the offline probability cutoff.

### Live / replay metrics (dashboard)

Live metrics **depend on**:

- Which rows are in SQLite (per-domain stream replay),
- **Alert threshold** (`GET .../metrics?threshold=` and the Performance slider; default 50 before bootstrap),
- **`suggested_threshold`** returned by the API (~90th percentile of stored scores, after ≥15 rows) — the React app applies it once per tab visit so “alert rate” is not stuck at 0% when most scores are below 50,
- **`operational_alert_rate`** vs **`fraud_rate`** — ingest-time `is_alert` (env `ALERT_THRESHOLD`) vs thresholded `fraud_score` (tooltip on the alert pill when they differ),
- Labeled **precision/recall/F1** need **`actual_class`** persisted (0/1); the repository normalizes labels when computing confusion counts.

**Example snapshot (development discussion, not committed as a benchmark):**

- ~2,127 labeled transactions in window, alert rate ~1.1%, **recall 100%**, **precision ~13%**, **F1 ~23%** at a mid-scale threshold (~50), confusion matrix approximately TP 3 / FP 20 / FN 0 / TN 2104.

**Purpose of recording this:** It captures **operational tradeoffs** (high recall, many FPs) and the **small-N fraud** issue. Future updates should replace this with **dated** snapshots or a pointer to an automated evaluation report.

---

## Future decisions (planned)

Each item states **purpose** so we remember why it exists when we update this file later.

| Decision | Purpose |
|----------|---------|
| **Align “production” evaluation with the plan** | Separate **offline** holdout metrics (time-based split, AUC-PR, calibration) from **live** monitoring; avoid comparing training F1 to a 2k-row window with ~3 frauds. |
| **Threshold policy** | Move from “slider only” to **documented policy**: choose thresholds from **cost** (FN vs FP / review capacity) or constraints; keep slider for **what-if** exploration. |
| ~~**Artifact versioning**~~ | **Partially done:** each score persists **`scoring_context`** (artifact SHA-256, feature-schema hash, deployment id, API version, offline probability threshold when model loaded). Next: champion–challenger flags, Postgres, richer drift dashboards. |
| **Close plan gaps intentionally** | Prioritize **imbalance experiments** and **additional classical models** before or in parallel with deep models; add **champion–challenger** or shadow scoring if we simulate real deploys. |
| **Production model commitment** | **No default:** prod uses a model only after **try/test/compare** across candidates and an explicit **promote** step (see **Experimentation → production**). Update this file when the prod champion changes. |
| **Streaming hardening** | Idempotent consumers, clear semantics for Kafka vs direct API path, optional PostgreSQL for durability as in the plan. |
| **Explainability cost** | Ensure SHAP (or faster approximations) fits **latency budget** at target throughput. |

We will **edit this table** as decisions are made, deferred, or completed (move completed rows into the revision log or a “Done” subsection).

---

## Revision log

| Date | Summary |
|------|---------|
| 2026-05-03 | Initial `project_status.md`: documented implementation snapshot, offline results from `models/model_stats.json`, example live metrics and caveats, and future decision table with rationale. |
| 2026-05-03 | **Production-hardening:** `scoring_context` on API/DB rows; `/ready`, `/version`; metrics vs model-stats scope labels; training `--split time`, train-only normal profile, training metadata + `column_contract` for lightweight imports; settings `ENVIRONMENT`, `DEPLOYMENT_ID`, `API_VERSION`, `READY_REQUIRES_MODEL`; Kafka scorer uses same settings. |
| 2026-05-03 | **Models section:** documented training candidates (LR, HGB, RF), selection rule (AUC-PR), ranking on current `model_stats.json`, live ensemble tracks vs roadmap in the master plan. |
| 2026-05-03 | **Experimentation vs prod:** clarified that current champion is provisional; added workflow (experiment → evaluate → compare → promote) and future-decision row for explicit production model commitment. |
| 2026-05-03 | **`production_readiness.md`:** prioritized backlog (ML, scoring, API, data, Kafka, frontend, ops). **Stream:** error handling + logging, source recreation on `StopIteration`; **WebSocket** `finally` disconnect; **`LOG_LEVEL`** config. |
| 2026-05-03 | **Multi-Domain Monitoring Wall:** Completed the implementation of a unified multi-domain dashboard (`App.jsx`). Integrated `DomainManager` to orchestrate isolated streams and scoring contexts. Added `DatasetRegistry` pattern to enforce zero leakage between training and streaming temporal splits. Added full support for Kaggle CC and PaySim datasets running concurrently. |
| 2026-05-03 | **ML Pipeline Upgrades:** Fixed Pydantic validation issue, upgraded dependencies using `uv`. Added `XGBoost`, `LightGBM`, `Isolation Forest`, `SMOTE` resampling, and `CalibratedClassifierCV` to `train.py`. Implemented `PyTorch Autoencoder` and real `shap.TreeExplainer` integration. Generated synthetic dataset and successfully ran full training pipeline. |
| 2026-05-03 | **Dataset tabs + four-domain registry:** Replaced the visible card/detail wall with browser-style dataset tabs so the detail dashboard is the primary screen. Added IEEE-CIS and BAF adapters to the registry, prepared BAF from Kaggle (`800,000` train / `200,000` stream, zero overlap), trained a BAF LightGBM artifact, fixed domain CSV streaming to avoid the legacy generated database source, made live source summaries and EDA read each domain's split metadata, and made actual-label + SHAP handling domain-aware for non-Kaggle schemas. IEEE-CIS remains blocked only by missing Kaggle authentication/competition access on this machine. |
| 2026-05-03 | **SQLite + metrics UX:** Wrapped all `FraudRepository` SQL in the same `RLock` as writes; replaced fragile `dict(sqlite3.Row)` with explicit key mapping (fixes concurrent read/write errors and row conversion crashes). Extended `/domains/{domain}/metrics` with `suggested_threshold`, `operational_alert_rate`, `score_percentiles`, stricter label coercion, and clearer interpretation text. Frontend bootstraps threshold per dataset tab from `suggested_threshold`. Documented IEEE-CIS preparation via `--raw-path` to a manual Kaggle extract. |

---

## Related files

- `README.md` — setup, training command, Docker, tests.
- `fraud_detection_project_plan.md` — full academic / product vision and phased build.
- `models/model_stats.json` — regenerated by training; source of truth for current offline benchmark table until the next train.
- `backend/app/ops/scoring_manifest.py` — build-time lineage dict for each score.
- `backend/app/ml/column_contract.py` — canonical `MODEL_FEATURE_COLUMNS` list (numpy-free import path).
- `production_readiness.md` — production-gap analysis and suggested roadmap (pair with this file).
