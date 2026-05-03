# Fraud Analyst Architecture

Fraud Analyst is split into four runtime layers:

1. Transaction source: either `data/creditcard.csv` or the synthetic stream generator.
2. Scoring backend: FastAPI, SQLite, a deterministic ensemble contract, and WebSocket push.
3. Streaming bridge: optional Kafka producer and consumer helpers for the `transactions` and `fraud_alerts` topics.
4. Dashboard: React operations interface with live feed, analytics, explainability, model performance, and EDA tabs.

The scoring contract is intentionally stable:

```text
raw transaction -> engineered features -> model track scores -> final 0-100 score -> explanation -> storage/broadcast
```

The current demo ensemble uses calibrated heuristics that mirror the planned production tracks:

- Classical track: supervised tabular signal using V14, V12, V17, V10, V4, amount z-score, and time bucket.
- Autoencoder track: reconstruction-error style anomaly score.
- LSTM sequence track: pseudo-user transaction history, velocity, and amount jumps.
- TabTransformer track: feature interaction score.
- Meta learner: weighted fusion with agreement bonuses.

When trained artifacts are added, replace each scoring method behind `FraudScorer.score()` without changing the API or dashboard.

