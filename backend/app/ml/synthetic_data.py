from __future__ import annotations

import random
import uuid
from datetime import datetime, timezone
from typing import Any, Iterator


class SyntheticTransactionGenerator(Iterator[dict[str, Any]]):
    """Produces a realistic-enough stream when the Kaggle CSV is unavailable."""

    def __init__(self, fraud_rate: float = 0.035, seed: int = 42) -> None:
        self.random = random.Random(seed)
        self.fraud_rate = fraud_rate
        self.index = 0
        self.burst_remaining = 0

    def __iter__(self) -> "SyntheticTransactionGenerator":
        return self

    def __next__(self) -> dict[str, Any]:
        self.index += 1
        if self.index % 95 == 0:
            self.burst_remaining = self.random.randint(3, 7)

        is_fraud = self.burst_remaining > 0 or self.random.random() < self.fraud_rate
        if self.burst_remaining > 0:
            self.burst_remaining -= 1

        amount = self._amount(is_fraud)
        tx: dict[str, Any] = {
            "tx_id": f"demo-{self.index:08d}",
            "Time": float(self.index * self.random.randint(1, 4)),
            "Amount": round(amount, 2),
            "Class": 1 if is_fraud else 0,
            "live_timestamp": datetime.now(timezone.utc).isoformat(),
        }

        for feature_index in range(1, 29):
            tx[f"V{feature_index}"] = self.random.gauss(0, 1.0)

        # Introduce messiness: 5% of normal transactions have extreme outliers
        if not is_fraud and self.random.random() < 0.05:
            for _ in range(self.random.randint(1, 3)):
                f_idx = self.random.randint(1, 28)
                tx[f"V{f_idx}"] += self.random.gauss(0, 4.0)

        # For fraud, shift distributions but keep significant overlap
        # 20% of fraud is "stealthy" and looks mostly normal
        if is_fraud and self.random.random() > 0.20:
            shifts = {
                "V3": self.random.gauss(-2.5, 2.0),
                "V4": self.random.gauss(2.0, 1.5),
                "V7": self.random.gauss(-2.0, 2.5),
                "V10": self.random.gauss(-3.0, 2.0),
                "V11": self.random.gauss(1.5, 1.5),
                "V12": self.random.gauss(-3.5, 2.0),
                "V14": self.random.gauss(-4.0, 2.5),
                "V16": self.random.gauss(-2.0, 1.5),
                "V17": self.random.gauss(-3.0, 2.0),
            }
            num_shifts = self.random.randint(3, 9)
            keys_to_shift = self.random.sample(list(shifts.keys()), num_shifts)
            for k in keys_to_shift:
                tx[k] += shifts[k]

        # Round all features at the end
        for feature_index in range(1, 29):
            tx[f"V{feature_index}"] = round(tx[f"V{feature_index}"], 5)
        return tx

    def _amount(self, is_fraud: bool) -> float:
        if is_fraud:
            if self.random.random() < 0.35:
                return self.random.uniform(700.0, 5500.0)
            return self.random.lognormvariate(5.0, 0.9)
        if self.random.random() < 0.08:
            return self.random.uniform(350.0, 1500.0)
        return self.random.lognormvariate(3.35, 0.95)


def one_demo_transaction(fraud: bool = False) -> dict[str, Any]:
    generator = SyntheticTransactionGenerator(fraud_rate=1.0 if fraud else 0.0)
    return next(generator)

