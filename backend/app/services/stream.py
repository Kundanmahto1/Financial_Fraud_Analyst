from __future__ import annotations

import asyncio
import csv
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.database import FraudRepository
from app.ml.feature_engineering import PCA_FEATURES
from app.ml.scoring import FraudScorer
from app.ml.synthetic_data import SyntheticTransactionGenerator
from app.services.broadcaster import ConnectionManager

logger = logging.getLogger("fraud_analyst.stream")


class CsvTransactionSource(Iterator[dict[str, Any]]):
    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self._file = None
        self._reader = None
        self._index = 0
        self._open()

    def __iter__(self) -> "CsvTransactionSource":
        return self

    def __next__(self) -> dict[str, Any]:
        assert self._reader is not None
        try:
            row = next(self._reader)
        except StopIteration:
            self._open()
            row = next(self._reader)

        self._index += 1
        row["tx_id"] = row.get("tx_id") or f"csv-{self._index:08d}"
        row["live_timestamp"] = datetime.now(timezone.utc).isoformat()
        return row

    def close(self) -> None:
        if self._file is not None:
            self._file.close()

    def _open(self) -> None:
        if self._file is not None:
            self._file.close()
        self._file = self.csv_path.open("r", newline="", encoding="utf-8")
        self._reader = csv.DictReader(self._file)


class DatabaseTransactionSource(Iterator[dict[str, Any]]):
    def __init__(self, repository: FraudRepository, batch_size: int = 500) -> None:
        self.repository = repository
        self.batch_size = batch_size
        self.offset = 0
        self.buffer: list[dict[str, Any]] = []
        self.buffer_index = 0

    def __iter__(self) -> "DatabaseTransactionSource":
        return self

    def __next__(self) -> dict[str, Any]:
        if self.buffer_index >= len(self.buffer):
            self.buffer = self.repository.generated_batch(self.offset, self.batch_size)
            self.buffer_index = 0
            if not self.buffer:
                self.offset = 0
                self.buffer = self.repository.generated_batch(self.offset, self.batch_size)
                if not self.buffer:
                    raise StopIteration
            self.offset += len(self.buffer)

        row = self.buffer[self.buffer_index]
        self.buffer_index += 1
        tx = {
            "tx_id": row["tx_id"],
            "Time": row["Time"],
            "Amount": row["Amount"],
            "Class": row["Class"],
            "live_timestamp": datetime.now(timezone.utc).isoformat(),
        }
        for feature in PCA_FEATURES:
            tx[feature] = row[feature]
        return tx


class StreamManager:
    def __init__(
        self,
        repository: FraudRepository,
        broadcaster: ConnectionManager,
        scorer: FraudScorer,
        dataset_path: Path,
        tx_per_second: float = 2.0,
        stream_source: str = "auto",
    ) -> None:
        self.repository = repository
        self.broadcaster = broadcaster
        self.scorer = scorer
        self.dataset_path = dataset_path
        self.tx_per_second = max(tx_per_second, 0.1)
        self.stream_source = stream_source
        self._task: asyncio.Task | None = None
        self._running = False
        self._source: Iterator[dict[str, Any]] | None = None

    @property
    def running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    def status(self) -> str:
        return "running" if self.running else "stopped"

    async def start(self) -> None:
        if self.running:
            return
        self._running = True
        try:
            self._source = self._make_source()
        except Exception:
            self._running = False
            raise
        self._task = asyncio.create_task(self._run(), name="fraud-demo-stream")

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if hasattr(self._source, "close"):
            self._source.close()  # type: ignore[attr-defined]
        self._task = None

    async def set_speed(self, tx_per_second: float) -> None:
        self.tx_per_second = max(float(tx_per_second), 0.1)

    async def _run(self) -> None:
        assert self._source is not None
        delay = 1.0 / self.tx_per_second
        while self._running:
            try:
                raw = next(self._source)
            except StopIteration:
                logger.warning("Transaction source exhausted; recreating source")
                if not self._running:
                    break
                self._source = self._make_source()
                await asyncio.sleep(delay)
                continue
            try:
                result = self.scorer.score(raw)
                self.repository.save_result(result)
                await self.broadcaster.broadcast({"type": "transaction", "payload": result})
            except Exception:
                logger.exception("Error processing transaction; skipping row")
            await asyncio.sleep(delay)

    def _make_source(self) -> Iterator[dict[str, Any]]:
        """Pick a row source. Per-domain stream.csv takes precedence for 'auto' so domains never
        share the global generated_transactions table (Kaggle-shaped) by mistake."""
        dataset_type = getattr(self.scorer, "dataset_type", "kaggle_cc")

        if self.stream_source == "csv":
            if self.dataset_path.exists():
                return CsvTransactionSource(self.dataset_path)
            raise FileNotFoundError(f"Stream CSV not found: {self.dataset_path}")

        if self.stream_source in {"auto", "csv"} and self.dataset_path.exists():
            return CsvTransactionSource(self.dataset_path)

        if self.stream_source in {"auto", "generated", "database"}:
            if dataset_type == "kaggle_cc" and self.repository.generated_count() > 0:
                return DatabaseTransactionSource(self.repository)
            if self.stream_source in {"generated", "database"}:
                return SyntheticTransactionGenerator()

        return SyntheticTransactionGenerator()
