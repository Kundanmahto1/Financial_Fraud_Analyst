from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

try:
    from app.database import FraudRepository
    from app.ml.scoring import FraudScorer
    from app.services.broadcaster import ConnectionManager
    from app.services.stream import StreamManager
except Exception as exc:  # pragma: no cover - documents missing optional deps.
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(IMPORT_ERROR is not None, f"Stream dependencies unavailable: {IMPORT_ERROR}")
class StreamManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_manager_persists_synthetic_transactions(self) -> None:
        repo = FraudRepository(ROOT / "data" / "test_stream.sqlite3")
        repo.init_db()
        manager = StreamManager(
            repository=repo,
            broadcaster=ConnectionManager(),
            scorer=FraudScorer(),
            dataset_path=ROOT / "data" / "missing-creditcard.csv",
            tx_per_second=120,
        )

        await manager.start()
        await asyncio.sleep(0.05)
        await manager.stop()

        self.assertGreater(repo.metrics()["total_transactions"], 0)
        repo.close()


if __name__ == "__main__":
    unittest.main()

