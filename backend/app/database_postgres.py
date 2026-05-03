from __future__ import annotations

import json
import threading
from typing import Any

import psycopg


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


class PostgresFraudRepository:
    """PostgreSQL backend mirroring the SQLite fraud repository API."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._lock = threading.RLock()
        self._connection = psycopg.connect(dsn, autocommit=False)

    def init_db(self) -> None:
        with self._lock, self._connection.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS transactions (
                    tx_id TEXT PRIMARY KEY,
                    event_time TEXT NOT NULL,
                    amount DOUBLE PRECISION NOT NULL,
                    fraud_score DOUBLE PRECISION NOT NULL,
                    risk_status TEXT NOT NULL,
                    actual_class INTEGER,
                    is_alert INTEGER NOT NULL,
                    model_scores TEXT NOT NULL,
                    features TEXT NOT NULL,
                    shap_values TEXT NOT NULL,
                    scoring_context TEXT NOT NULL DEFAULT '{}',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                CREATE INDEX IF NOT EXISTS idx_transactions_created_at
                    ON transactions(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_transactions_alerts
                    ON transactions(is_alert, fraud_score DESC);
                """
            )
        self._connection.commit()

    def save_result(self, result: dict[str, Any]) -> None:
        scoring_ctx = result.get("scoring_context") or {}
        if not isinstance(scoring_ctx, dict):
            scoring_ctx = {}
        with self._lock, self._connection.cursor() as cur:
            cur.execute(
                """
                INSERT INTO transactions (
                    tx_id, event_time, amount, fraud_score, risk_status,
                    actual_class, is_alert, model_scores, features, shap_values,
                    scoring_context
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tx_id) DO UPDATE SET
                    event_time = EXCLUDED.event_time,
                    amount = EXCLUDED.amount,
                    fraud_score = EXCLUDED.fraud_score,
                    risk_status = EXCLUDED.risk_status,
                    actual_class = EXCLUDED.actual_class,
                    is_alert = EXCLUDED.is_alert,
                    model_scores = EXCLUDED.model_scores,
                    features = EXCLUDED.features,
                    shap_values = EXCLUDED.shap_values,
                    scoring_context = EXCLUDED.scoring_context
                """,
                (
                    result["tx_id"],
                    result["event_time"],
                    float(result["amount"]),
                    float(result["fraud_score"]),
                    result["risk_status"],
                    result.get("actual_class"),
                    1 if result.get("is_alert") else 0,
                    json.dumps(result["model_scores"], default=_json_default),
                    json.dumps(result["features"], default=_json_default),
                    json.dumps(result["shap_values"], default=_json_default),
                    json.dumps(scoring_ctx, default=_json_default),
                ),
            )
        self._connection.commit()

    def list_transactions(
        self, limit: int = 100, offset: int = 0, status: str | None = None
    ) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 500))
        offset = max(0, offset)
        where = ""
        params: list[Any] = []
        if status:
            where = "WHERE risk_status = %s"
            params.append(status.upper())
        params.extend([limit, offset])
        with self._lock, self._connection.cursor(row_factory=psycopg.rows.dict_row) as cur:
            cur.execute(
                f"""
                SELECT * FROM transactions
                {where}
                ORDER BY created_at DESC
                LIMIT %s OFFSET %s
                """,
                params,
            )
            rows = cur.fetchall()
        return [self._row_to_dict(dict(r)) for r in rows]

    def list_alerts(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 500))
        offset = max(0, offset)
        with self._lock, self._connection.cursor(row_factory=psycopg.rows.dict_row) as cur:
            cur.execute(
                """
                SELECT * FROM transactions
                WHERE is_alert = 1
                ORDER BY fraud_score DESC, created_at DESC
                LIMIT %s OFFSET %s
                """,
                (limit, offset),
            )
            rows = cur.fetchall()
        return [self._row_to_dict(dict(r)) for r in rows]

    def get_transaction(self, tx_id: str) -> dict[str, Any] | None:
        with self._lock, self._connection.cursor(row_factory=psycopg.rows.dict_row) as cur:
            cur.execute("SELECT * FROM transactions WHERE tx_id = %s", (tx_id,))
            row = cur.fetchone()
        return self._row_to_dict(dict(row)) if row else None

    def metrics(self, threshold: float = 50.0) -> dict[str, Any]:
        with self._lock, self._connection.cursor(row_factory=psycopg.rows.dict_row) as cur:
            cur.execute("SELECT fraud_score, actual_class FROM transactions")
            rows = cur.fetchall()
        total = len(rows)
        if total == 0:
            return {
                "total_transactions": 0,
                "alert_count": 0,
                "fraud_rate": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "threshold": threshold,
                "confusion_matrix": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
                "metrics_scope": "live_operational",
                "metrics_interpretation": (
                    "Computed on stored fraud_score vs threshold; not offline holdout."
                ),
            }

        tp = fp = tn = fn = 0
        alert_count = 0
        labeled_count = 0
        for row in rows:
            predicted = float(row["fraud_score"]) >= threshold
            alert_count += 1 if predicted else 0
            actual = row["actual_class"]
            if actual is None:
                continue
            labeled_count += 1
            if predicted and actual == 1:
                tp += 1
            elif predicted and actual == 0:
                fp += 1
            elif not predicted and actual == 0:
                tn += 1
            elif not predicted and actual == 1:
                fn += 1

        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall
            else None
        )
        return {
            "total_transactions": total,
            "alert_count": alert_count,
            "fraud_rate": round(alert_count / total, 4),
            "precision": round(precision, 4) if precision is not None else None,
            "recall": round(recall, 4) if recall is not None else None,
            "f1": round(f1, 4) if f1 is not None else None,
            "labeled_count": labeled_count,
            "actual_fraud_seen": tp + fn,
            "actual_legit_seen": tn + fp,
            "threshold": threshold,
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "metrics_scope": "live_operational",
            "metrics_interpretation": (
                "Computed on stored fraud_score vs threshold; not offline holdout."
            ),
        }

    def analytics(self) -> dict[str, Any]:
        rows = self.list_transactions(limit=500, offset=0)
        rows.reverse()
        return {
            "timeline": rows,
            "status_counts": self._status_counts(),
            "amount_buckets": self._amount_buckets(),
            "ground_truth_counts": self._ground_truth_counts(),
            "score_buckets": self._score_buckets(),
            "volume_by_minute": self._volume_by_minute(),
            "source_summary": {"total": 0, "fraud": 0, "fraud_rate": 0.0},
        }

    def clear_transactions(self) -> None:
        with self._lock, self._connection.cursor() as cur:
            cur.execute("DELETE FROM transactions")
        self._connection.commit()

    def generated_count(self) -> int:
        return 0

    def generated_batch(self, offset: int, limit: int = 500) -> list[dict[str, Any]]:
        return []

    def purge_old_transactions(self, days: int) -> int:
        if days <= 0:
            return 0
        days = min(int(days), 3650)
        with self._lock, self._connection.cursor() as cur:
            cur.execute(
                """
                DELETE FROM transactions
                WHERE created_at < NOW() - (%s * INTERVAL '1 day')
                """,
                (days,),
            )
            n = cur.rowcount or 0
        self._connection.commit()
        return int(n)

    def ping(self) -> None:
        with self._lock, self._connection.cursor() as cur:
            cur.execute("SELECT 1")

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def _status_counts(self) -> dict[str, int]:
        with self._lock, self._connection.cursor() as cur:
            cur.execute(
                "SELECT risk_status, COUNT(*) FROM transactions GROUP BY risk_status"
            )
            rows = cur.fetchall()
        return {str(r[0]): int(r[1]) for r in rows}

    def _amount_buckets(self) -> list[dict[str, Any]]:
        buckets = [
            (0, 25),
            (25, 75),
            (75, 150),
            (150, 500),
            (500, 1500),
            (1500, 100000000),
        ]
        output = []
        for low, high in buckets:
            with self._lock, self._connection.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        SUM(CASE WHEN is_alert = 1 THEN 1 ELSE 0 END),
                        SUM(CASE WHEN is_alert = 0 THEN 1 ELSE 0 END)
                    FROM transactions
                    WHERE amount >= %s AND amount < %s
                    """,
                    (low, high),
                )
                alerts, normal = cur.fetchone() or (0, 0)
            output.append(
                {
                    "bucket": f"{low}-{high if high < 100000000 else 'max'}",
                    "alerts": int(alerts or 0),
                    "normal": int(normal or 0),
                }
            )
        return output

    def _ground_truth_counts(self) -> dict[str, int]:
        with self._lock, self._connection.cursor() as cur:
            cur.execute(
                """
                SELECT actual_class, COUNT(*) FROM transactions
                WHERE actual_class IS NOT NULL GROUP BY actual_class
                """
            )
            rows = cur.fetchall()
        legit = sum(int(c) for a, c in rows if int(a) == 0)
        fraud = sum(int(c) for a, c in rows if int(a) == 1)
        return {"legit": legit, "fraud": fraud}

    def _score_buckets(self) -> list[dict[str, Any]]:
        buckets = [(0, 20), (20, 40), (40, 50), (50, 70), (70, 85), (85, 101)]
        output = []
        for low, high in buckets:
            with self._lock, self._connection.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*) FROM transactions
                    WHERE fraud_score >= %s AND fraud_score < %s
                    """,
                    (low, high),
                )
                (count,) = cur.fetchone()
            output.append(
                {"bucket": f"{low}-{high if high <= 100 else 100}", "count": int(count or 0)}
            )
        return output

    def _volume_by_minute(self) -> list[dict[str, Any]]:
        with self._lock, self._connection.cursor(row_factory=psycopg.rows.dict_row) as cur:
            cur.execute(
                """
                SELECT
                    to_char(date_trunc('minute', created_at AT TIME ZONE 'UTC'), 'YYYY-MM-DD"T"HH24:MI') AS minute,
                    COUNT(*) AS volume,
                    SUM(CASE WHEN is_alert = 1 THEN 1 ELSE 0 END) AS alerts,
                    AVG(fraud_score) AS average_score
                FROM transactions
                GROUP BY 1
                ORDER BY 1 DESC
                LIMIT 60
                """
            )
            rows = cur.fetchall()
        records = [
            {
                "minute": r["minute"],
                "volume": int(r["volume"] or 0),
                "alerts": int(r["alerts"] or 0),
                "average_score": round(float(r["average_score"] or 0.0), 2),
            }
            for r in rows
        ]
        records.reverse()
        return records

    def _row_to_dict(self, data: dict[str, Any]) -> dict[str, Any]:
        for key in ("model_scores", "features", "shap_values"):
            if key in data and isinstance(data[key], str):
                data[key] = json.loads(data[key])
        if "scoring_context" in data and isinstance(data["scoring_context"], str):
            try:
                parsed = json.loads(data["scoring_context"])
                data["scoring_context"] = parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                data["scoring_context"] = {}
        data["is_alert"] = bool(data.get("is_alert"))
        if "predicted_class" not in data:
            data["predicted_class"] = 1 if data.get("is_alert") else 0
        return data
