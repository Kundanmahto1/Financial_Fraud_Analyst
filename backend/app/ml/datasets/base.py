"""Abstract base class for dataset adapters.

Each fraud-detection domain (Kaggle CC, PaySim, IEEE-CIS, BAF, …) must
implement this interface so that training, scoring, and streaming can
operate identically regardless of which dataset is active.
"""

from __future__ import annotations

import hashlib
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("fraud_analyst.datasets")


@dataclass
class SplitResult:
    """Returned by ``load_and_split`` to document what was produced."""

    dataset_type: str
    train_path: Path
    stream_path: Path
    train_rows: int
    stream_rows: int
    train_fraud: int
    stream_fraud: int
    train_fraud_rate: float
    stream_fraud_rate: float
    temporal_split_point: str
    stream_duration_description: str


class DatasetAdapter(ABC):
    """Contract every domain adapter must satisfy."""

    # ---- identity -------------------------------------------------------
    @property
    @abstractmethod
    def name(self) -> str:
        """Short key used in paths and API, e.g. ``'kaggle_cc'``."""

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-readable name shown in the dashboard."""

    @property
    @abstractmethod
    def label_column(self) -> str:
        """Column that contains the fraud/legit label (0/1)."""

    @property
    @abstractmethod
    def temporal_column(self) -> str:
        """Column used for time-based sorting and splitting."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Short description of the domain for the frontend."""

    # ---- feature contract -----------------------------------------------
    @abstractmethod
    def feature_columns(self) -> list[str]:
        """Ordered list of numeric feature columns for the model.

        These are the columns the model actually sees during fit/predict,
        **after** any feature engineering has been applied.
        """

    # ---- data lifecycle -------------------------------------------------
    @abstractmethod
    def load_and_split(
        self,
        raw_path: Path,
        output_dir: Path,
        *,
        train_ratio: float = 0.80,
    ) -> SplitResult:
        """Read raw CSV, time-sort, split, engineer, and write train/stream CSVs.

        The split must be strictly temporal (train = earlier rows, stream =
        later rows) so the model never sees future data.

        ``output_dir`` is typically ``data/domains/{self.name}/``.
        """

    @abstractmethod
    def add_training_features(self, df: Any) -> Any:
        """Add engineered columns to a pandas DataFrame for training.

        Statistics (means, stds) must be computed on training data only.
        """

    @abstractmethod
    def stream_row_to_scorer_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        """Convert a raw CSV row from stream.csv into the dict that
        ``FraudScorer.score()`` expects.

        This is the adapter-specific translation layer between CSV columns
        and the scoring engine.
        """

    # ---- helpers --------------------------------------------------------
    def feature_schema_fingerprint(self) -> str:
        """Deterministic hash of the feature column list."""
        raw = "|".join(self.feature_columns())
        return hashlib.sha256(raw.encode()).hexdigest()

    def validate_no_overlap(
        self, train_path: Path, stream_path: Path
    ) -> bool:
        """Quick check: hash first 3 columns of each row and verify zero overlap."""
        import csv

        def _hashes(path: Path) -> set[str]:
            with path.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                keys = set()
                for row in reader:
                    vals = [row.get(name, "") for name in (reader.fieldnames or [])]
                    keys.add(hashlib.md5("|".join(str(v) for v in vals).encode()).hexdigest())
                return keys

        train_keys = _hashes(train_path)
        stream_keys = _hashes(stream_path)
        overlap = train_keys & stream_keys
        if overlap:
            logger.error(
                "DATA LEAKAGE DETECTED: %d rows appear in both train and stream",
                len(overlap),
            )
            return False
        logger.info("Overlap check passed: 0 shared rows between train and stream")
        return True
