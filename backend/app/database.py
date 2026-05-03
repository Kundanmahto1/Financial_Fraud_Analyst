from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _sql_row_to_mapping(row: sqlite3.Row) -> dict[str, Any]:
    """Build a dict from sqlite3.Row without relying on dict(row) (fragile across Python/sqlite)."""
    return {key: row[key] for key in row.keys()}


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Linear interpolation percentile, pct in [0, 100]. `sorted_values` must be sorted ascending."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    if pct <= 0:
        return float(sorted_values[0])
    if pct >= 100:
        return float(sorted_values[-1])
    k = (len(sorted_values) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_values) - 1)
    if f == c:
        return float(sorted_values[f])
    return float(sorted_values[f] + (sorted_values[c] - sorted_values[f]) * (k - f))


def _coerce_binary_label(value: Any) -> int | None:
    if value is None:
        return None
    try:
        v = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return v if v in (0, 1) else None


class FraudRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(
            self.database_path,
            check_same_thread=False,
            isolation_level=None,
            timeout=30.0,
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA busy_timeout=30000")

    def init_db(self) -> None:
        with self._lock:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS transactions (
                    tx_id TEXT PRIMARY KEY,
                    event_time TEXT NOT NULL,
                    amount REAL NOT NULL,
                    fraud_score REAL NOT NULL,
                    risk_status TEXT NOT NULL,
                    actual_class INTEGER,
                    is_alert INTEGER NOT NULL,
                    model_scores TEXT NOT NULL,
                    features TEXT NOT NULL,
                    shap_values TEXT NOT NULL,
                    scoring_context TEXT NOT NULL DEFAULT '{}',
                    domain TEXT NOT NULL DEFAULT 'kaggle_cc',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_transactions_created_at
                    ON transactions(created_at DESC);

                CREATE INDEX IF NOT EXISTS idx_transactions_alerts
                    ON transactions(is_alert, fraud_score DESC);

                CREATE TABLE IF NOT EXISTS generated_transactions (
                    tx_id TEXT PRIMARY KEY,
                    stream_order INTEGER NOT NULL,
                    scheduled_time TEXT NOT NULL,
                    source_time REAL NOT NULL,
                    Time REAL NOT NULL,
                    Amount REAL NOT NULL,
                    V1 REAL NOT NULL, V2 REAL NOT NULL, V3 REAL NOT NULL, V4 REAL NOT NULL,
                    V5 REAL NOT NULL, V6 REAL NOT NULL, V7 REAL NOT NULL, V8 REAL NOT NULL,
                    V9 REAL NOT NULL, V10 REAL NOT NULL, V11 REAL NOT NULL, V12 REAL NOT NULL,
                    V13 REAL NOT NULL, V14 REAL NOT NULL, V15 REAL NOT NULL, V16 REAL NOT NULL,
                    V17 REAL NOT NULL, V18 REAL NOT NULL, V19 REAL NOT NULL, V20 REAL NOT NULL,
                    V21 REAL NOT NULL, V22 REAL NOT NULL, V23 REAL NOT NULL, V24 REAL NOT NULL,
                    V25 REAL NOT NULL, V26 REAL NOT NULL, V27 REAL NOT NULL, V28 REAL NOT NULL,
                    Class INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_generated_scheduled_time
                    ON generated_transactions(scheduled_time);
                """
            )
            self._migrate_transactions_schema()

    def _migrate_transactions_schema(self) -> None:
        rows = self._connection.execute("PRAGMA table_info(transactions)").fetchall()
        columns = {row[1] for row in rows}
        if "scoring_context" not in columns:
            self._connection.execute(
                "ALTER TABLE transactions ADD COLUMN scoring_context TEXT NOT NULL DEFAULT '{}'"
            )
        if "domain" not in columns:
            self._connection.execute(
                "ALTER TABLE transactions ADD COLUMN domain TEXT NOT NULL DEFAULT 'kaggle_cc'"
            )

    def save_result(self, result: dict[str, Any]) -> None:
        scoring_ctx = result.get("scoring_context") or {}
        if not isinstance(scoring_ctx, dict):
            scoring_ctx = {}
        with self._lock:
            self._connection.execute(
                """
                INSERT OR REPLACE INTO transactions (
                    tx_id, event_time, amount, fraud_score, risk_status,
                    actual_class, is_alert, model_scores, features, shap_values,
                    scoring_context, domain
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    result.get("domain", "kaggle_cc"),
                ),
            )

    def list_transactions(
        self, limit: int = 100, offset: int = 0, status: str | None = None, domain: str = "kaggle_cc"
    ) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 500))
        offset = max(0, offset)
        params: list[Any] = [domain]
        where = "WHERE domain = ?"
        if status:
            where += " AND risk_status = ?"
            params.append(status.upper())
        params.extend([limit, offset])

        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT * FROM transactions
                {where}
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                params,
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def list_alerts(self, limit: int = 100, offset: int = 0, domain: str = "kaggle_cc") -> list[dict[str, Any]]:
        limit = max(1, min(limit, 500))
        offset = max(0, offset)
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM transactions
                WHERE is_alert = 1 AND domain = ?
                ORDER BY fraud_score DESC, created_at DESC
                LIMIT ? OFFSET ?
                """,
                (domain, limit, offset),
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def get_transaction(self, tx_id: str, domain: str = "kaggle_cc") -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM transactions WHERE tx_id = ? AND domain = ?", (tx_id, domain)
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def metrics(self, threshold: float = 50.0, domain: str = "kaggle_cc") -> dict[str, Any]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT fraud_score, actual_class, is_alert
                FROM transactions
                WHERE domain = ?
                """,
                (domain,),
            ).fetchall()
        total = len(rows)
        if total == 0:
            return {
                "total_transactions": 0,
                "alert_count": 0,
                "fraud_rate": 0.0,
                "operational_alert_rate": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "threshold": threshold,
                "suggested_threshold": None,
                "score_percentiles": {},
                "confusion_matrix": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
                "metrics_scope": "live_operational",
                "metrics_interpretation": (
                    "Computed on stored fraud_score vs threshold; not offline holdout."
                ),
            }

        scores = sorted(float(row["fraud_score"]) for row in rows)
        score_percentiles = {
            "p50": round(_percentile(scores, 50), 2),
            "p75": round(_percentile(scores, 75), 2),
            "p90": round(_percentile(scores, 90), 2),
            "p95": round(_percentile(scores, 95), 2),
        }
        suggested_threshold: float | None = None
        if len(scores) >= 15:
            raw = _percentile(scores, 90)
            suggested_threshold = float(max(20.0, min(88.0, round(raw, 1))))

        ingest_alerts = sum(1 for row in rows if int(row["is_alert"] or 0) == 1)

        tp = fp = tn = fn = 0
        alert_count = 0
        labeled_count = 0
        for row in rows:
            score = float(row["fraud_score"])
            predicted = score >= threshold
            alert_count += 1 if predicted else 0
            actual = _coerce_binary_label(row["actual_class"])
            if actual is None:
                continue
            labeled_count += 1
            if predicted and actual == 1:
                tp += 1
            elif predicted and actual == 0:
                fp += 1
            elif not predicted and actual == 0:
                tn += 1
            else:
                fn += 1

        if labeled_count == 0:
            precision = None
            recall = None
            f1 = None
        else:
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            )
        positives = tp + fn
        return {
            "total_transactions": total,
            "alert_count": alert_count,
            "fraud_rate": round(alert_count / total, 4),
            "operational_alert_rate": round(ingest_alerts / total, 4),
            "precision": round(precision, 4) if precision is not None else None,
            "recall": round(recall, 4) if recall is not None else None,
            "f1": round(f1, 4) if f1 is not None else None,
            "labeled_count": labeled_count,
            "actual_fraud_seen": positives,
            "actual_legit_seen": tn + fp,
            "threshold": threshold,
            "suggested_threshold": suggested_threshold,
            "score_percentiles": score_percentiles,
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "metrics_scope": "live_operational",
            "metrics_interpretation": (
                "Alert rate uses fraud_score vs the dashboard threshold; "
                "operational_alert_rate matches is_alert at ingest (env ALERT_THRESHOLD). "
                "Recall/precision need labeled rows (actual_class). "
                "Suggested threshold is ~90th percentile of recent scores for demo visibility."
            ),
        }

    def analytics(self, domain: str = "kaggle_cc") -> dict[str, Any]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT event_time, amount, fraud_score, risk_status, actual_class, is_alert, created_at
                FROM transactions
                WHERE domain = ?
                ORDER BY created_at DESC
                LIMIT 500
                """,
                (domain,),
            ).fetchall()
            records = [self._row_to_dict(row) for row in rows]
            records.reverse()
            return {
                "timeline": records,
                "status_counts": self._status_counts(domain),
                "amount_buckets": self._amount_buckets(domain),
                "ground_truth_counts": self._ground_truth_counts(domain),
                "score_buckets": self._score_buckets(domain),
                "volume_by_minute": self._volume_by_minute(domain),
                "source_summary": self.source_summary(),
            }

    def clear_transactions(self) -> None:
        with self._lock:
            self._connection.execute("DELETE FROM transactions")

    def generated_count(self) -> int:
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) AS count FROM generated_transactions"
            ).fetchone()
        return int(row["count"] if row else 0)

    def generated_batch(self, offset: int, limit: int = 500) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 5000))
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM generated_transactions
                ORDER BY stream_order, tx_id
                LIMIT ? OFFSET ?
                """,
                (limit, max(offset, 0)),
            ).fetchall()
        return [_sql_row_to_mapping(row) for row in rows]

    def source_summary(self) -> dict[str, Any]:
        try:
            with self._lock:
                row = self._connection.execute(
                    """
                    SELECT
                        COUNT(*) AS total,
                        SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END) AS fraud,
                        MIN(scheduled_time) AS start_time,
                        MAX(scheduled_time) AS end_time
                    FROM generated_transactions
                    """
                ).fetchone()
        except sqlite3.OperationalError:
            return {"total": 0, "fraud": 0, "fraud_rate": 0.0}

        total = int(row["total"] or 0)
        fraud = int(row["fraud"] or 0)
        return {
            "total": total,
            "fraud": fraud,
            "legit": total - fraud,
            "fraud_rate": round(fraud / total, 6) if total else 0.0,
            "start_time": row["start_time"],
            "end_time": row["end_time"],
        }

    def ping(self) -> None:
        with self._lock:
            self._connection.execute("SELECT 1")

    def purge_old_transactions(self, days: int) -> int:
        if days <= 0:
            return 0
        days = min(int(days), 3650)
        with self._lock:
            cur = self._connection.execute(
                "DELETE FROM transactions WHERE created_at < datetime('now', ?)",
                (f"-{days} days",),
            )
            return int(cur.rowcount or 0)

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def _status_counts(self, domain: str) -> dict[str, int]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT risk_status, COUNT(*) AS count
                FROM transactions
                WHERE domain = ?
                GROUP BY risk_status
                """,
                (domain,),
            ).fetchall()
        return {row["risk_status"]: int(row["count"]) for row in rows}

    def _amount_buckets(self, domain: str) -> list[dict[str, Any]]:
        buckets = [
            (0, 25),
            (25, 75),
            (75, 150),
            (150, 500),
            (500, 1500),
            (1500, 100000000),
        ]
        output = []
        with self._lock:
            for low, high in buckets:
                row = self._connection.execute(
                    """
                    SELECT
                        SUM(CASE WHEN is_alert = 1 THEN 1 ELSE 0 END) AS alerts,
                        SUM(CASE WHEN is_alert = 0 THEN 1 ELSE 0 END) AS normal
                    FROM transactions
                    WHERE amount >= ? AND amount < ? AND domain = ?
                    """,
                    (low, high, domain),
                ).fetchone()
                output.append(
                    {
                        "bucket": f"{low}-{high if high < 100000000 else 'max'}",
                        "alerts": int(row["alerts"] or 0),
                        "normal": int(row["normal"] or 0),
                    }
                )
        return output

    def _ground_truth_counts(self, domain: str) -> dict[str, int]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT actual_class, COUNT(*) AS count
                FROM transactions
                WHERE actual_class IS NOT NULL AND domain = ?
                GROUP BY actual_class
                """,
                (domain,),
            ).fetchall()
        return {
            "legit": sum(int(row["count"]) for row in rows if int(row["actual_class"]) == 0),
            "fraud": sum(int(row["count"]) for row in rows if int(row["actual_class"]) == 1),
        }

    def _score_buckets(self, domain: str) -> list[dict[str, Any]]:
        buckets = [(0, 20), (20, 40), (40, 50), (50, 70), (70, 85), (85, 101)]
        output = []
        with self._lock:
            for low, high in buckets:
                row = self._connection.execute(
                    """
                    SELECT COUNT(*) AS count
                    FROM transactions
                    WHERE fraud_score >= ? AND fraud_score < ? AND domain = ?
                    """,
                    (low, high, domain),
                ).fetchone()
                output.append(
                    {"bucket": f"{low}-{high if high <= 100 else 100}", "count": int(row["count"] or 0)}
                )
        return output

    def _volume_by_minute(self, domain: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT
                    substr(created_at, 1, 16) AS minute,
                    COUNT(*) AS volume,
                    SUM(CASE WHEN is_alert = 1 THEN 1 ELSE 0 END) AS alerts,
                    AVG(fraud_score) AS average_score
                FROM transactions
                WHERE domain = ?
                GROUP BY minute
                ORDER BY minute DESC
                LIMIT 60
                """,
                (domain,),
            ).fetchall()
        records = [
            {
                "minute": row["minute"],
                "volume": int(row["volume"] or 0),
                "alerts": int(row["alerts"] or 0),
                "average_score": round(float(row["average_score"] or 0.0), 2),
            }
            for row in rows
        ]
        records.reverse()
        return records

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        data = _sql_row_to_mapping(row)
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
