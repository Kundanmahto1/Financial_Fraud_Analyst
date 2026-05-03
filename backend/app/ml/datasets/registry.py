"""Dataset adapter registry.

Central mapping from dataset-type keys to adapter classes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.ml.datasets.base import DatasetAdapter


def get_adapter(dataset_type: str) -> DatasetAdapter:
    """Return an adapter instance for the given dataset type."""
    adapters = _build_registry()
    if dataset_type not in adapters:
        available = ", ".join(sorted(adapters.keys()))
        raise ValueError(
            f"Unknown dataset type '{dataset_type}'. Available: {available}"
        )
    return adapters[dataset_type]()


def list_adapters() -> dict[str, type[DatasetAdapter]]:
    """Return the full registry (for API endpoints, etc.)."""
    return _build_registry()


def _build_registry() -> dict[str, type[DatasetAdapter]]:
    from app.ml.datasets.baf import BAFAdapter
    from app.ml.datasets.ieee_cis import IEEECISAdapter
    from app.ml.datasets.kaggle_cc import KaggleCCAdapter
    from app.ml.datasets.paysim import PaySimAdapter

    return {
        "kaggle_cc": KaggleCCAdapter,
        "paysim": PaySimAdapter,
        "ieee_cis": IEEECISAdapter,
        "baf": BAFAdapter,
    }
