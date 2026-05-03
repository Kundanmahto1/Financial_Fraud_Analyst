from app.ml.scoring import FraudScorer
from pathlib import Path

# Test Kaggle CC scorer
print("=== Testing Kaggle CC Scorer ===")
scorer_cc = FraudScorer(models_dir=Path("d:/downloads/Fraud_Analyst/models"), dataset_type="kaggle_cc")
result_cc = scorer_cc.score({
    "Time": 100.0, "Amount": 50.0, "Class": 0,
    **{f"V{i}": 0.1 for i in range(1, 29)},
    "live_timestamp": "2026-01-01T00:00:00Z",
})
print(f"  tx_id={result_cc['tx_id']}, score={result_cc['fraud_score']}, status={result_cc['risk_status']}")

# Test PaySim scorer
print("=== Testing PaySim Scorer ===")
scorer_ps = FraudScorer(models_dir=Path("d:/downloads/Fraud_Analyst/models"), dataset_type="paysim")
result_ps = scorer_ps.score({
    "step": 10, "type": "TRANSFER", "amount": 10000, "isFraud": 0,
    "oldbalanceOrg": 50000, "newbalanceOrig": 40000,
    "oldbalanceDest": 0, "newbalanceDest": 10000,
    "live_timestamp": "2026-01-01T00:00:00Z",
})
print(f"  tx_id={result_ps['tx_id']}, score={result_ps['fraud_score']}, status={result_ps['risk_status']}")
print("Both scorers work!")
