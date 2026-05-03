# Multi-Domain Fraud Monitoring System

**Implementation status:** The tabbed dashboard, four dataset adapters, temporal `prepare_datasets` splits, domain-scoped streaming (`data/domains/{domain}/stream.csv`), and per-domain models under `models/{domain}/` are implemented. Operational details, commands, and metrics behavior are in **`README.md`** and **`project_status.md`**.

## Problem

The system currently trains and streams from a single dataset (Kaggle Credit Card). Each candidate fraud dataset has **completely different feature schemas** — they can't share models. The user wants:

1. **Tabbed domain dashboard** — the detail dashboard is the primary screen, with browser-style tabs for switching datasets
2. **No data leakage** — streaming data must be strictly separated from training data
3. **Week-long streams** — each domain streams at least 7 simulated days of unseen data
4. **Honest generalization** — the model scores transactions it has never seen during training

## Data Leakage Prevention Strategy

> [!CAUTION]
> This is the most critical design constraint. For each dataset:
> 1. **Time-split only** — sort by temporal column, first N% for training, remainder for streaming
> 2. **Streaming holdout is NEVER used in training** — not even for validation/CV
> 3. **Feature engineering** (e.g., z-scores, means) is fit on training split only, applied to stream split
> 4. **The stream holdout file** is saved separately from the training file to make accidental leakage structurally impossible

```
dataset_raw.csv
  ├── data/domains/{name}/train.csv    ← used by train.py ONLY
  ├── data/domains/{name}/stream.csv   ← used by streaming ONLY (model never sees this)
  └── models/{name}/fraud_model.joblib ← trained on train.csv only
```

## Dataset Feature Comparison

| Dataset | Rows | Fraud Rate | Temporal Column | Key Features | Label |
|---------|------|------------|-----------------|--------------|-------|
| **Kaggle CC** | 284k | 0.17% | `Time` (seconds) | V1-V28 (PCA), Amount | `Class` |
| **PaySim** | 6.3M | ~1.2% | `step` (hours) | type, amount, balance deltas | `isFraud` |
| **IEEE-CIS** | 590k | 3.5% | `TransactionDT` (timedelta) | 400+ columns (cards, devices, emails) | `isFraud` |
| **BAF** | 1M | ~2.4% | `month` (0-7) | income, credit_risk_score, device_os, 30 features | `fraud_bool` |

**None of these share feature schemas. Each needs its own adapter, model, scorer, and stream.**

---

## Proposed Changes

### Phase 1: Dataset Adapter Framework

#### [NEW] `backend/app/ml/datasets/base.py`
Abstract base class `DatasetAdapter`:
```python
class DatasetAdapter(ABC):
    name: str                    # e.g. "kaggle_cc"
    display_name: str            # e.g. "Credit Card (Kaggle)"
    label_column: str            # e.g. "Class"
    temporal_column: str         # e.g. "Time"
    
    def feature_columns(self) -> list[str]: ...
    def load_and_split(self, raw_path, output_dir, train_ratio=0.8) -> SplitResult: ...
    def add_training_features(self, df) -> DataFrame: ...
    def stream_row_to_features(self, row: dict) -> dict: ...
```

`load_and_split` enforces:
- Sort by temporal column
- Write `train.csv` and `stream.csv` to `data/domains/{name}/`
- Log split point and row counts for audit

#### [NEW] `backend/app/ml/datasets/kaggle_cc.py`
Wraps existing logic from `column_contract.py` + `dataset_features.py`. Features: V1–V28, Amount, Time, engineered (amount_log, hour, time_bucket, amount_zscore_global).

#### [NEW] `backend/app/ml/datasets/paysim.py`
Features: `type` (one-hot → 5 cols), `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`, **engineered**: `balance_error_orig` (amount vs actual change — known strong signal), `balance_error_dest`, `amount_log`, `hour` (from step).

#### [NEW] `backend/app/ml/datasets/ieee_cis.py`
Feature engineering: Select top ~50 features from 400+ (based on known importance from competition solutions), handle heavy NaN patterns (fill + indicator columns), encode key categoricals (ProductCD, card4, card6, P_emaildomain).

#### [NEW] `backend/app/ml/datasets/baf.py`
Features: All ~30 columns. Encode categoricals (payment_type, employment_status, housing_status, device_os). Scale numerics.

#### [NEW] `backend/app/ml/datasets/registry.py`
```python
ADAPTERS = {
    "kaggle_cc": KaggleCCAdapter,
    "paysim": PaySimAdapter,
    "ieee_cis": IEEECISAdapter,
    "baf": BAFAdapter,
}
```

---

### Phase 2: Data Preparation Script

#### [NEW] `backend/app/ml/prepare_datasets.py`
CLI tool: `python -m app.ml.prepare_datasets --dataset kaggle_cc --raw-path ../creditcard.csv`

For each dataset:
1. Load raw CSV
2. Time-sort
3. Split at 80% mark → `data/domains/{name}/train.csv` + `data/domains/{name}/stream.csv`
4. Log split stats (row counts, fraud rates per split, temporal boundaries)
5. Validate no row appears in both files

> [!IMPORTANT]
> **Stream duration**: Each stream.csv must represent ~1 week of simulated time. For datasets where the holdout is shorter (Kaggle CC holdout spans ~1 day in `Time`), we remap timestamps to simulate 7 days with realistic inter-transaction gaps.

---

### Phase 3: Multi-Model Training

#### [MODIFY] `backend/app/ml/train.py`
- Add `--dataset-type` argument (default: `kaggle_cc`)
- Use adapter's `feature_columns()` and `add_training_features()` instead of hardcoded imports
- Output to `models/{dataset_type}/` subdirectory
- Store `dataset_type` in `model_stats.json`
- Adapter's feature contract goes into the artifact (not the global `MODEL_FEATURE_COLUMNS`)

Training command becomes:
```bash
python -m app.ml.train --dataset-type kaggle_cc --dataset data/domains/kaggle_cc/train.csv --output-dir models/kaggle_cc
python -m app.ml.train --dataset-type paysim --dataset data/domains/paysim/train.csv --output-dir models/paysim
```

---

### Phase 4: Multi-Domain Backend

#### [MODIFY] `backend/app/ml/scoring.py`
- `FraudScorer` takes an adapter instance to know which features to use
- Adapter tells it which columns to extract, which heuristic tracks make sense
- For non-PCA datasets, the heuristic classical/autoencoder tracks are replaced with the trained model's output only (no V14-based heuristics on PaySim data)

#### [NEW] `backend/app/services/domain_manager.py`
Orchestrates multiple domains simultaneously:
```python
class DomainManager:
    domains: dict[str, DomainContext]  # name → {scorer, stream_manager, repository_table_prefix}
```
Each domain has:
- Its own `FraudScorer` (loading from `models/{name}/`)
- Its own `StreamManager` (streaming from `data/domains/{name}/stream.csv`)
- Transactions stored with a `domain` column in the DB to keep them separate

#### [MODIFY] `backend/app/database.py`
- Add `domain TEXT NOT NULL DEFAULT 'kaggle_cc'` column to `transactions` table
- All queries accept optional `domain` filter
- Analytics/metrics computed per-domain

#### [MODIFY] `backend/app/main.py`
New API endpoints:
```
GET  /domains                    → list of active domains with metadata
GET  /domains/{name}/transactions
GET  /domains/{name}/alerts
GET  /domains/{name}/metrics
GET  /domains/{name}/analytics
GET  /domains/{name}/model-stats
POST /domains/{name}/stream/start
POST /domains/{name}/stream/stop
```
Keep existing endpoints working (defaulting to `kaggle_cc`) for backward compatibility.

WebSocket broadcasts tagged with domain:
```json
{"type": "transaction", "domain": "kaggle_cc", "payload": {...}}
```

---

### Phase 5: Simultaneous Dashboard

#### [MODIFY] `frontend/src/App.jsx`
Complete redesign of the main layout:

**Layout concept: Multi-panel monitoring wall**
```
┌─────────────────────────────────────────────────┐
│  FRAUD ANALYST — Multi-Domain Monitoring System │
├────────────┬────────────┬───────────┬───────────┤
│ Credit Card│  PaySim    │ IEEE-CIS  │   BAF     │
│ (Kaggle)   │ (Mobile $) │(E-Commerce)│(Accounts)│
│            │            │           │           │
│ Score: 0.80│ Score: 0.76│ Score: 0.82│Score:0.71│
│ Model: HGB │ Model: XGB │ Model: RF │ Model:LGB│
│ Stream: ▶  │ Stream: ▶  │ Stream: ▶ │ Stream: ▶│
│            │            │           │           │
│ [live feed]│ [live feed]│[live feed]│[live feed]│
│ [alerts]   │ [alerts]   │ [alerts]  │ [alerts]  │
├────────────┴────────────┴───────────┴───────────┤
│ Detailed View (click any domain to expand)      │
│ [Analytics] [Explainability] [Performance]      │
└─────────────────────────────────────────────────┘
```

Each domain panel shows:
- Domain name + dataset info
- Live transaction count + alert rate
- Active model name + AUC-PR
- Mini live feed (last 5 transactions)
- Stream start/stop control
- Quick confusion matrix

Clicking a domain panel expands it into the full detail view (analytics, SHAP, performance) for that domain.

WebSocket handler filters messages by `domain` field and routes to correct panel.

---

## Open Questions

> [!IMPORTANT]
> **Dataset download decision**: Datasets are downloaded through Kaggle/KaggleHub. PaySim and BAF are prepared locally. IEEE-CIS requires local Kaggle authentication and accepted competition terms before `kagglehub.competition_download("ieee-fraud-detection")` can fetch the files.

> [!IMPORTANT]
> **Implementation order**: I'd suggest building the adapter framework + data prep script first, then training one additional dataset (PaySim — largest at 6.3M rows), verifying the multi-model backend works, and then adding the remaining datasets. This avoids a big-bang integration. Does that order work?

> [!IMPORTANT]
> **Frontend decision**: Domain panels are not the top-level card wall anymore. The detail dashboard is always visible, and datasets are selected through browser-style tabs above the dashboard workspace.

## Verification Plan

### Data Integrity
- After `prepare_datasets`, verify zero row overlap between train.csv and stream.csv (row hash check)
- Verify temporal ordering: max(train.Time) < min(stream.Time)
- Verify fraud rate is reported per-split

### Model Quality
- Train each domain model on train.csv only
- Stream stream.csv through the scorer
- Report live metrics (precision/recall/F1) — these are real generalization metrics since the model never saw stream data

### Frontend
- All domain panels update simultaneously via WebSocket
- Clicking a panel shows correct domain-specific data
- SHAP features show correct names per domain (not V1-V28 for PaySim)
