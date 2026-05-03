from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("PROJECT_ROOT", str(ROOT))
os.environ.setdefault("START_DEMO_STREAM", "false")
os.environ.setdefault("FRAUD_DB_PATH", str(ROOT / "data" / "test_api.sqlite3"))

try:
    from fastapi.testclient import TestClient

    from app.main import app
    from app.ml.synthetic_data import one_demo_transaction
except Exception as exc:  # pragma: no cover - documents missing optional deps.
    TestClient = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(TestClient is None, f"FastAPI test dependencies unavailable: {IMPORT_ERROR}")
class ApiTests(unittest.TestCase):
    def test_score_transaction_then_explain(self) -> None:
        assert TestClient is not None
        with TestClient(app) as client:
            transaction = one_demo_transaction(fraud=True)
            transaction["tx_id"] = "api-test-critical"

            response = client.post("/score", json=transaction)
            self.assertEqual(response.status_code, 200)
            scored = response.json()
            self.assertEqual(scored["tx_id"], "api-test-critical")
            self.assertGreaterEqual(scored["fraud_score"], 50)

            explain = client.get("/explain/api-test-critical")
            self.assertEqual(explain.status_code, 200)
            payload = explain.json()
            self.assertEqual(payload["tx_id"], "api-test-critical")
            self.assertIn("feature_contributions", payload["explanation"])


if __name__ == "__main__":
    unittest.main()

