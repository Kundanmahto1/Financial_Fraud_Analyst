from __future__ import annotations

import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.scoring import FraudScorer, risk_status
from app.ml.synthetic_data import one_demo_transaction


class FraudScorerTests(unittest.TestCase):
    def test_fraud_like_transaction_scores_higher_than_normal(self) -> None:
        scorer = FraudScorer()
        normal = scorer.score(one_demo_transaction(fraud=False))
        suspicious = scorer.score(one_demo_transaction(fraud=True))

        self.assertGreater(suspicious["fraud_score"], normal["fraud_score"])
        self.assertIn(suspicious["risk_status"], {"MEDIUM", "HIGH", "CRITICAL"})
        self.assertIn("model_scores", suspicious)
        self.assertIn("shap_values", suspicious)
        ctx = suspicious.get("scoring_context")
        self.assertIsInstance(ctx, dict)
        self.assertIn("feature_schema_hash", ctx)
        self.assertIn("api_version", ctx)
        self.assertEqual(ctx.get("alert_threshold"), 50.0)

    def test_risk_status_thresholds(self) -> None:
        self.assertEqual(risk_status(12), "NORMAL")
        self.assertEqual(risk_status(32), "LOW")
        self.assertEqual(risk_status(55), "MEDIUM")
        self.assertEqual(risk_status(72), "HIGH")
        self.assertEqual(risk_status(91), "CRITICAL")


if __name__ == "__main__":
    unittest.main()
