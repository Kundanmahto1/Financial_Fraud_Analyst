# Real-Time Credit Card Fraud Detection System
### Final Year Major Project — Full Plan

---

## Project Vision

A **real-time fraud detection system** that simulates a live transaction stream, runs each transaction through a trained model ensemble (classical ML + deep models), assigns a fraud risk score, and displays everything on a live React dashboard — with explainability, alerting, and model performance monitoring baked in.

> **Core Philosophy:** ML handles volume and speed. Deep models add reconstruction-based and sequential intelligence. AI (LLM layer) handles reasoning and communication — if needed.

---

## Reference Projects (What We're Going Beyond)

| Repo | What It Does | What's Missing |
|---|---|---|
| [shakiliitju/Credit-Card-Fraud-Detection](https://github.com/shakiliitju/Credit-Card-Fraud-Detection-Using-Machine-Learning) | KNN, LR, SVM, DT in a Jupyter notebook | No imbalance handling, no deployment, no UI, no pipeline |
| [HmbleCreator/scoreFi-2.0](https://github.com/HmbleCreator/scoreFi-2.0) | Risk scoring (0–1000) for DeFi wallets | Runs once, dumps CSV, no streaming, no real-time anything |

**Borrowed ideas:** Risk score concept (ScoreFi) + model benchmarking structure (shakiliitju). Everything else is original.

---

## Dataset Registry (Multi-Domain)

The system features a complete **Dataset Registry Pattern** for processing disparate fraud domains:

**1. Kaggle Credit Card Fraud (Built)**
- 284,807 transactions (European cardholders, 2013)
- 492 fraud cases (~0.17%)
- 28 PCA-transformed features (V1–V28) + `Time` + `Amount` + `Class`

**2. PaySim (Mobile Money) (Built)**
- 6.3 million transactions (Synthetic mobile money)
- 8,213 fraud cases (~0.13%)
- Features like `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`

**3. Future Expansion (Pending Ingestion)**
- IEEE-CIS (E-commerce)
- BankSim (Retail Banking)
- BAF (Account Fraud)

---

## Full System Architecture

```
CSV Dataset
    ↓
Transaction Simulator (Python)
    ↓
Apache Kafka  ←──────────────────────────────┐
[topic: transactions]                        │
    ↓                                        │
Stream Processor (Python Consumer)           │
    ├── Preprocessing (scaler, feature eng.) │
    ├── ML Ensemble (classical models)       │
    ├── Autoencoder (reconstruction error)   │
    ├── LSTM (sequence context score)        │
    └── Neural Meta-Learner (final score)    │
    ↓                                        │
[topic: fraud_alerts] ───────────────────────┘
    ↓
FastAPI Backend
    ├── REST endpoints
    ├── WebSocket /ws/live
    └── SQLite / PostgreSQL
    ↓
React Dashboard (Multi-Domain Wall)
    ├── Domain Selector & Monitoring Wall (Multi-stream UI)
    ├── Live Transaction Feed per domain
    ├── Analytics & Charts
    ├── Alert Detail + SHAP Explainability
    ├── Model Performance Monitor
    └── Data Insights (EDA)
    ↓
[Optional] LLM AI Layer
    ├── Fraud Analyst Agent (NL reports)
    ├── Natural Language Query Interface
    └── End-of-session Summary Generator
```

---

## Phase 1 — Data & ML Foundation

### 1.1 Exploratory Data Analysis (EDA)

- Class distribution visualization (fraud vs. normal)
- Transaction amount distribution — fraud vs. normal
- Time-of-day fraud density heatmap
- PCA feature correlation matrix
- V14, V17, V12 deep-dive (historically highest fraud signal features)
- Outlier analysis in `Amount` and `Time`

All EDA visuals feed directly into Dashboard Tab 5.

---

### 1.2 Feature Engineering

On top of the 28 PCA features, engineer:

| Feature | Description |
|---|---|
| `tx_velocity` | Number of transactions in last 60 seconds (simulated) |
| `amount_zscore` | Z-score of amount vs. rolling mean |
| `time_bucket` | Hour-of-day risk bucket (0–23 mapped to risk tier) |
| `rolling_fraud_rate` | Fraud rate in a rolling 100-transaction window |
| `amount_log` | Log-transformed amount (handles skew) |

---

### 1.3 Imbalance Handling — Experiment All Three

Don't just use SMOTE blindly. Run all three, compare results:

1. **SMOTE** — oversample minority class synthetically
2. **RandomUnderSampler** — undersample majority class
3. **SMOTE + Tomek Links** — combined, cleans borderline cases
4. **VAE-generated synthetic fraud** — deep learning approach (see Phase 2)

Evaluate each using AUC-PR (correct metric for imbalanced data). Pick the best for final training.

---

### 1.4 Classical ML Models — Full Benchmarking

Train all, evaluate all, keep the best for the ensemble:

| Model | Why It's Here |
|---|---|
| Logistic Regression | Baseline, interpretable |
| Random Forest | Strong ensemble, handles nonlinearity |
| XGBoost | Industry standard for tabular fraud detection |
| LightGBM | Faster XGBoost, better on large data |
| Support Vector Machine | Good on high-dimensional PCA data |
| K-Nearest Neighbors | Simple, surprisingly competitive |
| Isolation Forest | Unsupervised anomaly detection — no labels needed |

**Evaluation metrics (not just accuracy):**
- Precision, Recall, F1
- AUC-ROC
- **AUC-PR (primary metric)** — correct for imbalanced data
- Calibration curve — are the probability scores meaningful?

---

## Phase 2 — Deep Models

### 2.1 Autoencoder (Unsupervised Anomaly Detection)

**Concept:** Train only on legitimate transactions. The autoencoder learns to compress and reconstruct "normal." Fraud = high reconstruction error.

**Architecture:**
```
Input (30 features)
    → Dense(16, ReLU)       ← Encoder
    → Dense(8, ReLU)
    → Dense(4, ReLU)        ← Bottleneck
    → Dense(8, ReLU)        ← Decoder
    → Dense(16, ReLU)
    → Dense(30, Linear)     ← Reconstruction
```

**Output:** Reconstruction error (MSE) per transaction → normalized to 0–100 fraud score.

**Why it's powerful:** Completely different paradigm from supervised ML. No labels needed at inference time. Catches novel fraud patterns that don't match historical fraud signatures.

---

### 2.2 LSTM (Sequential / Temporal Deep Learning)

**Concept:** Fraud happens in patterns over time. A fraudster tests with a small transaction, then hits big. An LSTM sees sequences and catches this. Static models treating each transaction independently miss it entirely.

**Implementation approach:**
- Since real user IDs are hidden, cluster users by PCA feature similarity → assign pseudo-user IDs
- Build sequences of N consecutive transactions per pseudo-user
- Feed sequence into LSTM → binary fraud probability output

**Architecture:**
```
Sequence Input (N transactions × 30 features)
    → LSTM(64 units)
    → Dropout(0.3)
    → LSTM(32 units)
    → Dropout(0.3)
    → Dense(16, ReLU)
    → Dense(1, Sigmoid)     ← Fraud probability
```

**Why it's powerful:** Context-aware detection. Mimics how real fraud systems at Visa/Mastercard actually work.

---

### 2.3 TabTransformer (Attention on Tabular Data)

**Concept:** Apply the Transformer self-attention mechanism to tabular features. Each feature attends to every other feature — V14 being high means something different depending on what V4 and V12 are simultaneously doing. XGBoost handles this statically; TabTransformer learns it dynamically.

**Architecture:**
```
Feature Embeddings (V1–V28 + Time + Amount)
    → Multi-Head Attention (4 heads)
    → LayerNorm + FFN
    → Multi-Head Attention (4 heads)
    → LayerNorm + FFN
    → Flatten → Dense(64) → Dense(1, Sigmoid)
```

**Why it's impressive:** SOTA tabular ML (2022–2024 papers are moving this direction). Shows awareness of modern ML research beyond standard notebooks.

---

### 2.4 Variational Autoencoder (VAE) — Synthetic Fraud Generation

**Concept:** Instead of SMOTE (linear interpolation), train a VAE on fraud transactions to learn the *latent distribution* of fraud. Sample from this distribution to generate realistic synthetic fraud. Train final models on real + VAE-generated fraud.

**Why it's impressive:** Generative deep learning applied to a practical problem. You're building a fraud simulator. Visually show generated samples vs. real fraud in PCA space on the dashboard.

---

### 2.5 Graph Neural Network (GNN) — Stretch Goal

**Concept:** Model fraud as a graph problem. Nodes = pseudo-users. Edges = transactions. Fraud rings form clusters — a compromised card hits the same merchants, the same fraud ring hits multiple cards. A GNN (GraphSAGE or Graph Attention Network) learns these relational patterns that tabular models ignore entirely.

**Implementation:** Approximate — cluster users by behavioral similarity, construct graph, train GAT.

**Framing for panel:** *"We modeled fraud as a graph problem, not a tabular problem."* That's a research-level statement.

> Even if not fully implemented, include GNN in your report as a designed future extension with architecture diagrams. It shows systems thinking.

---

## Phase 3 — Model Selection & Ensemble

### 3.1 Benchmarking All Models

Run every model (classical + deep) on the same train/test split. Compare:

```
Model               AUC-PR    AUC-ROC    F1      Recall   Precision
─────────────────────────────────────────────────────────────────────
Logistic Regression
Random Forest
XGBoost
LightGBM
SVM
KNN
Isolation Forest
Autoencoder
LSTM
TabTransformer
```

Pick the top performers. Discard underperformers. Be ruthless — the ensemble should only include models that add signal.

---

### 3.2 Heterogeneous Stacking Ensemble

The final system runs three parallel tracks and fuses them:

```
Transaction
    ↓                   ↓                    ↓
Classical Track     Deep Track 1         Deep Track 2
(XGBoost +          (Autoencoder         (LSTM sequence
LightGBM +          reconstruction       context score)
Random Forest)      error score)
    ↓                   ↓                    ↓
    └───────────────────┴────────────────────┘
                        ↓
              Neural Meta-Learner
              (small Dense network)
              takes all scores as input
                        ↓
               Final Fraud Score (0–100)
```

**Why three tracks:** Completely different modeling paradigms. Classical ML catches known patterns. Autoencoder catches novel anomalies. LSTM catches sequential fraud. Three independent signals agreeing on fraud is a very strong flag.

**Output:** Not binary (fraud/not fraud). A **continuous risk score 0–100**, with thresholds:
- 0–30: NORMAL
- 30–50: LOW RISK
- 50–70: MEDIUM RISK (flag for review)
- 70–85: HIGH RISK (auto-alert)
- 85–100: CRITICAL (simulate block)

---

### 3.3 Explainability — SHAP

For every flagged transaction, compute SHAP values:
- Which features pushed the score up?
- By how much?
- Compared to the average transaction?

SHAP output feeds the Dashboard Alert Detail panel. This is what makes it production-grade — not just "this is fraud" but "here's *why*."

---

## Phase 4 — Streaming Pipeline

### 4.1 Transaction Simulator

Python script that reads the Kaggle CSV and replays it in real-time:
- Configurable speed (1 tx/sec to 100 tx/sec)
- Adds live timestamps
- Simulates a real payment processor feed
- Can inject fraud bursts for demo purposes

### 4.2 Apache Kafka

Industry-standard message queue. Two topics:
- `transactions` — raw incoming transactions from simulator
- `fraud_alerts` — processed results with fraud scores

Kafka decouples data ingestion from processing. This alone on a resume signals serious backend engineering.

### 4.3 Stream Processor (Kafka Consumer)

Python service that:
1. Consumes from `transactions` topic
2. Applies the same preprocessing/scaling used during training
3. Runs transaction through the full ensemble (all three tracks)
4. Computes SHAP for high-score transactions
5. Publishes result to `fraud_alerts` topic
6. Writes to database

### 4.4 Storage

- **SQLite / PostgreSQL** — historical transaction storage, queryable by dashboard
- **Redis (optional)** — in-memory cache for live feed, sub-millisecond read

---

## Phase 5 — Backend API (FastAPI)

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/transactions` | Paginated transaction history |
| GET | `/alerts` | All flagged transactions |
| GET | `/metrics` | Current precision, recall, fraud rate |
| GET | `/model-stats` | Model performance benchmarks |
| GET | `/explain/{tx_id}` | SHAP breakdown for a transaction |
| WS | `/ws/live` | WebSocket — real-time transaction push |

---

## Phase 6 — React Dashboard

### Tab 1 — Live Feed
Real-time transaction table updating every second:
- Transaction ID, Amount, Time, Fraud Score (color-coded), Status
- NORMAL (green) / LOW (yellow) / MEDIUM (orange) / HIGH (red) / CRITICAL (pulsing red)
- Click any row → opens Alert Detail panel

### Tab 2 — Analytics
Live-updating charts:
- Fraud rate over time (line chart)
- Transaction volume per minute (bar chart)
- Amount distribution: flagged vs. normal (histogram)
- Time-of-day fraud density (heatmap)

### Tab 3 — Alert Detail & Explainability
Side panel on flagged transaction click:
- SHAP force plot — feature contributions to fraud score
- Transaction metadata
- Model track scores (what each of the three tracks said)
- [Optional] AI-generated investigation report

### Tab 4 — Model Performance
- Live confusion matrix (updating as stream runs)
- ROC curve + AUC-PR curve
- Running precision/recall on the stream
- Threshold tuning slider (move threshold, see precision/recall tradeoff live)

### Tab 5 — Data Insights
Pre-computed EDA visuals:
- Class imbalance chart
- Feature importance (SHAP summary)
- PCA variance explained
- Model benchmark comparison table

---

## Phase 7 — AI Layer (Evaluate After Ensemble)

> **Decision gate:** After the ensemble is built and performing well, evaluate if AI adds genuine value or is just decoration. Only add what makes sense.

### 7.1 AI Fraud Analyst Agent (High Value)
For CRITICAL transactions (score > 85), invoke an LLM (Claude API) with:
- Transaction details
- SHAP values
- Historical context

LLM generates a natural language investigation report. Not a template — genuine reasoning over the actual numbers.

### 7.2 Natural Language Query Interface (High Value)
Chat box on dashboard. User types natural language questions, LLM converts to API queries, responds conversationally:
- *"Show all transactions above ₹50,000 in the last hour"*
- *"What's the false positive rate right now?"*
- *"Why was transaction #28471 flagged?"*

### 7.3 Adaptive Threshold Advisor (Medium Value)
When analyst moves the fraud threshold slider, LLM explains the business consequence based on live metrics.

### 7.4 End-of-Session Summary Report (Medium Value)
After the 2-day stream completes, AI generates a full fraud investigation summary — peak hours, dominant patterns, recommendations — auto-downloaded as PDF.

### 7.5 LLM as Second Opinion (Evaluate Carefully)
For borderline transactions (score 40–65), pass to LLM for second opinion. Only include if it demonstrably improves precision — otherwise it's noise.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Data & ML | Python, Pandas, Scikit-learn, XGBoost, LightGBM, Imbalanced-learn |
| Deep Learning | PyTorch or TensorFlow/Keras |
| Explainability | SHAP |
| Streaming | Apache Kafka, kafka-python |
| Backend | FastAPI, WebSockets |
| Database | SQLite (dev) → PostgreSQL (production) |
| Cache | Redis (optional) |
| Frontend | React, Recharts / Chart.js, TailwindCSS |
| AI Layer | Anthropic Claude API / OpenAI API |
| Infrastructure | Docker Compose |

---

## Build Order

```
Phase 1: EDA + Feature Engineering + Imbalance Experiments
    ↓
Phase 2: Train all classical ML models, benchmark
    ↓
Phase 3: Train deep models (Autoencoder → LSTM → TabTransformer)
    ↓
Phase 4: Benchmark everything, select best, build ensemble
    ↓
Phase 5: Build Kafka streaming pipeline + stream processor
    ↓
Phase 6: FastAPI backend + WebSocket
    ↓
Phase 7: React dashboard
    ↓
Phase 8: Evaluate → add AI layer where it adds genuine value
```

---

## The Pitch (What You Say to Your Panel)

> *"Most fraud detection projects treat each transaction as an isolated event and end at a Jupyter notebook. We built a system. It has three parallel detection layers — classical ML for known patterns, an autoencoder that learns what normal looks like and flags deviations, and an LSTM that understands fraud as a sequence across time. A neural meta-learner fuses all three into a single risk score. This runs on a live Kafka stream, feeds a real-time React dashboard, and where appropriate, an LLM layer generates human-readable investigation reports. The architecture mirrors what fraud teams at Visa and Razorpay are actually building."*

---

## Key Differentiators from All Other College Projects

1. **Streaming pipeline** — Kafka, not a static CSV
2. **Three modeling paradigms** — classical, reconstruction-based, sequential
3. **Continuous risk score** — not binary fraud/not-fraud
4. **SHAP explainability** — live, per-transaction, visual
5. **Heterogeneous stacking ensemble** — models fused by a neural meta-learner
6. **Real-time React dashboard** — WebSocket-driven, live updates
7. **AI layer** — LLM reasoning on top of ML predictions (if it adds value)
8. **Docker Compose** — the whole system runs with one command

---

*Last updated: May 2026 | Dataset: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)*
