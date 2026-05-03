from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TransactionPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    Amount: float = Field(default=0.0, ge=0)
    Time: float = 0.0
    tx_id: str | None = None
    Class: int | None = None
    live_timestamp: str | None = None
    event_time: str | None = None
    id: str | None = None
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0

    def to_scorer_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)
