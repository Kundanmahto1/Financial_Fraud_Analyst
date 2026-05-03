"""Domain manager for multi-dataset fraud monitoring.

This service orchestrates a separate FraudScorer and StreamManager
for each active dataset domain (e.g. kaggle_cc, paysim).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from app.config import settings
from app.database import FraudRepository
from app.ml.scoring import FraudScorer
from app.services.broadcaster import ConnectionManager
from app.services.stream import StreamManager

logger = logging.getLogger("fraud_analyst.domain_manager")


@dataclass
class DomainContext:
    dataset_type: str
    scorer: FraudScorer
    stream_manager: StreamManager


class DomainManager:
    def __init__(self, repository: FraudRepository, broadcaster: ConnectionManager) -> None:
        self.repository = repository
        self.broadcaster = broadcaster
        self.domains: dict[str, DomainContext] = {}

    def init_domains(self) -> None:
        """Initialize scorers and streams for all registered domains."""
        from app.ml.datasets.registry import list_adapters

        adapters = list_adapters()
        for dataset_type, adapter_cls in adapters.items():
            logger.info("Initializing domain: %s", dataset_type)

            # 1. Create Scorer
            scorer = FraudScorer(
                alert_threshold=settings.alert_threshold,
                models_dir=settings.models_dir,
                environment=settings.environment,
                deployment_id=settings.deployment_id,
                api_version=settings.api_version,
                dataset_type=dataset_type,
            )

            # 2. Create StreamManager
            stream_path = settings.project_root / "data" / "domains" / dataset_type / "stream.csv"

            stream_manager = StreamManager(
                repository=self.repository,
                broadcaster=self.broadcaster,
                scorer=scorer,
                dataset_path=stream_path,
                tx_per_second=settings.demo_tx_per_second,
                stream_source="csv",
            )

            # Wrap scorer.score to inject domain tag into every result
            original_score = scorer.score

            def _score_with_domain(
                raw: dict[str, Any], domain: str = dataset_type, orig=original_score
            ) -> dict[str, Any]:
                result = orig(raw)
                result["domain"] = domain
                return result

            scorer.score = _score_with_domain  # type: ignore[assignment]

            self.domains[dataset_type] = DomainContext(
                dataset_type=dataset_type,
                scorer=scorer,
                stream_manager=stream_manager,
            )

    def get_context(self, dataset_type: str) -> DomainContext:
        if dataset_type not in self.domains:
            raise ValueError(f"Unknown domain: {dataset_type}")
        return self.domains[dataset_type]

    async def start_all(self) -> None:
        for ctx in self.domains.values():
            if not ctx.stream_manager.running:
                logger.info("Starting stream for domain %s", ctx.dataset_type)
                await ctx.stream_manager.start()

    async def stop_all(self) -> None:
        for ctx in self.domains.values():
            if ctx.stream_manager.running:
                await ctx.stream_manager.stop()
