# Fraud Analyst

Real-time credit card fraud detection system with a FastAPI backend, live WebSocket stream, SQLite storage, deterministic ensemble scoring, Kafka hooks, and a React dashboard.

## What Runs Today

- Configured to run multiple fraud domains concurrently via the `DomainManager`.
- Dataset adapters are registered for Kaggle CC, PaySim, IEEE-CIS, and BAF.
- Kaggle CC, PaySim, BAF, and IEEE-CIS can be prepared locally. IEEE-CIS can be downloaded via Kaggle (CLI / `kagglehub`) **or** by pointing `prepare_datasets` at an extracted competition folder (for example `ieee-fraud-detection/` with `train_transaction.csv`).
- Continuous fraud score using domain-specific isolated models, featuring automated hyperparameter and threshold calibration.
- Multi-domain API endpoints: `/domains`, `/domains/{domain}/transactions`, `/domains/{domain}/metrics`, etc.
- React dashboard uses browser-style dataset tabs so the detail dashboard is the main view and users switch domains directly. After enough rows are scored per tab, the UI picks a **suggested score threshold** (~90th percentile) so alert rate and recall are visible; you can still change the threshold in **Performance**.
- Optional Kafka bridge for `transactions` and `fraud_alerts`.

## Local Setup

All backend examples assume the **repository root** is your current directory (the folder that contains `backend/`, `frontend/`, and `.venv/`).

### Backend

**1. Create the venv and install dependencies (once):**

```powershell
# Use your actual clone path if it is not this one.
cd D:\downloads\Fraud_Analyst
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Use `python` instead of `py -3` if that is how you invoke Python on your machine.

**2. Start the API**

**Option A — script (recommended on Windows):** uses `.venv\Scripts\python.exe` when it exists, sets `PROJECT_ROOT`, and `cd`s into `backend` so `import app` works.

```powershell
cd D:\downloads\Fraud_Analyst
.\scripts\run_backend.ps1
```

Optional: another port or bind address (e.g. loopback only):

```powershell
.\scripts\run_backend.ps1 -Port 8001 -Bind 127.0.0.1
```

`.\run-backend.ps1` at the repo root is a thin wrapper that calls the same script.

**Option B — pure CLI (PowerShell, copy-paste):** the important details are **`python.exe`** (not `python` without extension—PowerShell often fails to invoke `..\.venv\Scripts\python`), the **call operator** `&`, working directory **`backend`**, and **`PROJECT_ROOT`**.

```powershell
cd D:\downloads\Fraud_Analyst
$env:PROJECT_ROOT = (Get-Location).Path
Set-Location .\backend
& ..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

One line from repo root:

```powershell
cd D:\downloads\Fraud_Analyst; $env:PROJECT_ROOT=(Get-Location).Path; Set-Location backend; & ..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

If you prefer not to `cd`, set `PYTHONPATH` to the `backend` folder instead:

```powershell
cd D:\downloads\Fraud_Analyst
$env:PROJECT_ROOT = (Get-Location).Path
$env:PYTHONPATH = (Resolve-Path .\backend).Path
& .\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
(With this variant you can stay in the repo root; uvicorn still loads `app.main:app`.)

**Why commands “don’t work” on Windows**

- `..\.venv\Scripts\python` (no `.exe`) is often **not** a valid command name in PowerShell → use **`python.exe`** and **`&`**.
- Running uvicorn **without** `cd backend` **and** without `PYTHONPATH` pointing at `backend` → **`ModuleNotFoundError: No module named 'app'`**.
- Port **8000** already in use → change `--port` or stop the other process.
- PowerShell may show uvicorn **INFO** lines in **red** (stderr); that is usually normal.

If the **Kaggle** live feed mixes `week-*` and `csv-*` transaction IDs, older SQLite rows used the legacy generated table; delete **`data/fraud_analyst.sqlite3`** (or your `FRAUD_DB_PATH`) and restart the API to stream only from each domain’s `stream.csv`.

### Frontend

From the **repository root**:

```powershell
cd D:\downloads\Fraud_Analyst
cd frontend
npm install
npm run dev
```

Open the dashboard at `http://localhost:5173` and the API docs at `http://localhost:8000/docs` (or the port you passed to `run_backend.ps1`).

## Dataset Registry

Datasets are managed via isolated adapters. Running `prepare_datasets` writes **`train.csv`**, **`stream.csv`**, and **`split_meta.json`** under `data/domains/{domain}/` (temporal split, no train/stream overlap).

Raw sources can live anywhere you pass as `--raw-path`, or come from `--download` where supported:

```text
# Example raw locations (your paths may differ)
creditcard.csv                          # Kaggle CC
ieee-fraud-detection/train_transaction.csv   # IEEE-CIS (+ train_identity.csv optional, same folder)
data/domains/baf/...                    # After download, or path to Base.csv
```

Prepare the datasets (run from **repository root**; use an absolute `PYTHONPATH` so it works from any shell):

```powershell
cd D:\downloads\Fraud_Analyst
$env:PYTHONPATH = (Resolve-Path .\backend).Path
.\.venv\Scripts\python.exe -m app.ml.prepare_datasets --dataset-type kaggle_cc --raw-path creditcard.csv
.\.venv\Scripts\python.exe -m app.ml.prepare_datasets --dataset-type paysim --download
.\.venv\Scripts\python.exe -m app.ml.prepare_datasets --dataset-type baf --download
# IEEE-CIS: Kaggle CLI / kagglehub (needs auth + competition terms), OR a local folder:
.\.venv\Scripts\python.exe -m app.ml.prepare_datasets --dataset-type ieee_cis --raw-path ieee-fraud-detection
```

## Live metrics API

`GET /domains/{domain}/metrics?threshold=` returns:

- **`fraud_rate`** — fraction of stored rows with `fraud_score` ≥ `threshold` (dashboard “alert rate” for the current slider).
- **`operational_alert_rate`** — fraction with **`is_alert`** at ingest (uses `ALERT_THRESHOLD` / scorer, usually aligned with a threshold of 50 on the 0–100 scale).
- **`recall` / `precision` / `f1`** — need rows with **`actual_class`** (0/1); labels come from stream CSV columns such as `Class`, `isFraud`, or `fraud_bool`.
- **`suggested_threshold`** and **`score_percentiles`** — help set a realistic threshold when most scores sit below 50.

## SQLite repository

`FraudRepository` uses a **re-entrant lock** around all reads and writes on the shared connection (demo stream thread + API threads). Row payloads are built with an explicit column mapping instead of `dict(sqlite3.Row)` for portability.

## Training Benchmarks

Run domain-specific training from the **repository root**. The training script handles class imbalance and memory limits based on dataset size.

```powershell
cd D:\downloads\Fraud_Analyst
$env:PYTHONPATH = (Resolve-Path .\backend).Path
.\.venv\Scripts\python.exe -m pip install -r backend\requirements-ml.txt
# Train Kaggle CC
.\.venv\Scripts\python.exe -m app.ml.train --dataset-type kaggle_cc --dataset data/domains/kaggle_cc/train.csv --output-dir models/kaggle_cc --split time
# Train PaySim
.\.venv\Scripts\python.exe -m app.ml.train --dataset-type paysim --dataset data/domains/paysim/train.csv --output-dir models/paysim --split time --sampling none --skip-meta
# Train BAF
.\.venv\Scripts\python.exe -m app.ml.train --dataset-type baf --dataset data/domains/baf/train.csv --output-dir models/baf --split time --skip-autoencoder --skip-meta
# Train IEEE-CIS after preparation
.\.venv\Scripts\python.exe -m app.ml.train --dataset-type ieee_cis --dataset data/domains/ieee_cis/train.csv --output-dir models/ieee_cis --split time --skip-autoencoder --skip-meta
```

The commands above create `models/{domain}/model_stats.json` for the frontend.

## Streaming Backed Replay

The backend uses the `stream.csv` files generated by `prepare_datasets` for each registered domain. `DomainManager` wires every domain to `data/domains/{domain}/stream.csv` so live replay stays isolated from training data.

## Docker

Demo mode:

```powershell
docker compose up --build
```

With Kafka:

```powershell
docker compose --profile streaming up --build
```

Kafka bridge commands run from the backend container or a local backend environment:

```powershell
python -m app.services.kafka_bridge produce --limit 1000
python -m app.services.kafka_bridge consume --limit 1000
```

## Tests

```powershell
cd D:\downloads\Fraud_Analyst
$env:PYTHONPATH = (Resolve-Path .\backend).Path
.\.venv\Scripts\python.exe -m unittest discover backend/tests
```
