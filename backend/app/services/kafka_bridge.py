from __future__ import annotations

import argparse
import json
import logging
import traceback
from typing import Any

from app.config import settings
from app.ml.scoring import FraudScorer
from app.ml.synthetic_data import SyntheticTransactionGenerator

logger = logging.getLogger("fraud_analyst.kafka")


def _load_kafka() -> Any:
    try:
        from kafka import KafkaConsumer, KafkaProducer
    except ImportError as exc:
        raise RuntimeError(
            "kafka-python is not installed. Install backend/requirements.txt or "
            "run the project in demo stream mode."
        ) from exc
    return KafkaConsumer, KafkaProducer


def produce_demo_transactions(limit: int = 1000) -> None:
    _, producer_cls = _load_kafka()
    producer = producer_cls(
        bootstrap_servers=settings.kafka_bootstrap_servers,
        value_serializer=lambda value: json.dumps(value).encode("utf-8"),
    )
    generator = SyntheticTransactionGenerator()
    for _ in range(limit):
        producer.send(settings.transactions_topic, next(generator))
    producer.flush()


def consume_and_score(limit: int | None = None) -> None:
    consumer_cls, producer_cls = _load_kafka()
    consumer = consumer_cls(
        settings.transactions_topic,
        bootstrap_servers=settings.kafka_bootstrap_servers,
        group_id="fraud-analyst-scorer",
        auto_offset_reset="earliest",
        enable_auto_commit=False,
        value_deserializer=lambda value: json.loads(value.decode("utf-8")),
    )
    producer = producer_cls(
        bootstrap_servers=settings.kafka_bootstrap_servers,
        value_serializer=lambda value: json.dumps(value).encode("utf-8"),
    )
    scorer = FraudScorer(
        alert_threshold=settings.alert_threshold,
        models_dir=settings.models_dir,
        environment=settings.environment,
        deployment_id=settings.deployment_id,
        api_version=settings.api_version,
    )

    processed = 0
    for message in consumer:
        try:
            result = scorer.score(message.value)
            producer.send(settings.alerts_topic, result)
            producer.flush()
            consumer.commit()
        except Exception as exc:
            logger.exception("Scoring failed; sending to DLQ")
            producer.send(
                settings.kafka_dlq_topic,
                {
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "payload": message.value,
                },
            )
            producer.flush()
            consumer.commit()
        processed += 1
        if limit is not None and processed >= limit:
            break
    producer.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Kafka bridge for Fraud Analyst")
    parser.add_argument("mode", choices={"produce", "consume"})
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()

    if args.mode == "produce":
        produce_demo_transactions(limit=args.limit)
    else:
        consume_and_score(limit=args.limit)


if __name__ == "__main__":
    main()
