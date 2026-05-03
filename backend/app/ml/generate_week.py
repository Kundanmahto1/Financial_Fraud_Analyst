from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.ml.dataset_features import add_training_features
from app.ml.feature_engineering import PCA_FEATURES


GENERATED_COLUMNS = [
    "tx_id",
    "stream_order",
    "scheduled_time",
    "source_time",
    "Time",
    "Amount",
    *PCA_FEATURES,
    "Class",
]


def generate_week(
    dataset_path: Path,
    database_path: Path,
    days: int = 7,
    seed: int = 42,
    max_rows: int | None = None,
) -> dict[str, int | str | float]:
    import numpy as np
    import pandas as pd

    df = pd.read_csv(dataset_path)
    required = {"Time", "Amount", "Class", *PCA_FEATURES}
    missing = required.difference(df.columns)
    if missing:
        raise SystemExit(f"Dataset is missing required columns: {sorted(missing)}")

    df = add_training_features(df)
    original_seconds = max(float(df["Time"].max() - df["Time"].min()), 1.0)
    week_seconds = days * 24 * 3600
    target_rows = int(len(df) * week_seconds / original_seconds)
    if max_rows is not None:
        target_rows = min(target_rows, int(max_rows))

    rng = np.random.default_rng(seed)
    sampled_positions = rng.integers(0, len(df), size=target_rows)
    generated = df.iloc[sampled_positions][["Time", "Amount", *PCA_FEATURES, "Class"]].reset_index(drop=True)

    day_offsets = rng.integers(0, days, size=target_rows) * 86400
    within_day = (generated["Time"].to_numpy(dtype=float) % 86400).astype(float)
    jitter = rng.normal(0, 90, size=target_rows)
    offsets = np.clip(day_offsets + within_day + jitter, 0, week_seconds - 1)
    order = np.argsort(offsets)
    generated = generated.iloc[order].reset_index(drop=True)
    offsets = offsets[order]

    feature_stds = df[list(PCA_FEATURES)].std().replace(0, 1).to_numpy(dtype=float)
    classes = generated["Class"].to_numpy(dtype=int)
    noise_scale = np.where(classes == 1, 0.055, 0.025).reshape(-1, 1)
    generated.loc[:, list(PCA_FEATURES)] = (
        generated[list(PCA_FEATURES)].to_numpy(dtype=float)
        + rng.normal(0, feature_stds, size=(target_rows, len(PCA_FEATURES))) * noise_scale
    )

    amount_noise = rng.lognormal(mean=0.0, sigma=np.where(classes == 1, 0.18, 0.10), size=target_rows)
    generated.loc[:, "Amount"] = np.maximum(0, generated["Amount"].to_numpy(dtype=float) * amount_noise).round(2)
    generated.loc[:, "Time"] = offsets.round(0)

    start = datetime.now(timezone.utc).replace(microsecond=0)
    scheduled_times = [
        (start + timedelta(seconds=float(offset))).isoformat()
        for offset in offsets
    ]
    generated.insert(0, "source_time", df.iloc[sampled_positions]["Time"].to_numpy()[order])
    generated.insert(0, "scheduled_time", scheduled_times)
    generated.insert(0, "tx_id", [f"week-{index + 1:09d}" for index in range(target_rows)])

    normal_indices = list(generated.index[generated["Class"].to_numpy(dtype=int) == 0])
    fraud_indices = list(generated.index[generated["Class"].to_numpy(dtype=int) == 1])
    rng.shuffle(normal_indices)
    rng.shuffle(fraud_indices)

    interval = max(220, target_rows // max(len(fraud_indices), 1))
    replay_order: list[int] = []
    normal_cursor = 0
    fraud_cursor = 0
    while normal_cursor < len(normal_indices) or fraud_cursor < len(fraud_indices):
        next_normal_cursor = min(normal_cursor + interval, len(normal_indices))
        replay_order.extend(normal_indices[normal_cursor:next_normal_cursor])
        normal_cursor = next_normal_cursor
        if fraud_cursor < len(fraud_indices):
            replay_order.append(fraud_indices[fraud_cursor])
            fraud_cursor += 1

    stream_order = [0] * target_rows
    for position, row_index in enumerate(replay_order):
        stream_order[row_index] = position
    generated.insert(1, "stream_order", stream_order)

    database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        connection.execute("DROP TABLE IF EXISTS generated_transactions")
        column_sql = ", ".join(
            [
                "tx_id TEXT PRIMARY KEY",
                "stream_order INTEGER NOT NULL",
                "scheduled_time TEXT NOT NULL",
                "source_time REAL NOT NULL",
                "Time REAL NOT NULL",
                "Amount REAL NOT NULL",
                *[f"{feature} REAL NOT NULL" for feature in PCA_FEATURES],
                "Class INTEGER NOT NULL",
            ]
        )
        connection.execute(f"CREATE TABLE generated_transactions ({column_sql})")
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_generated_scheduled_time ON generated_transactions(scheduled_time)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_generated_stream_order ON generated_transactions(stream_order)"
        )

        placeholders = ", ".join(["?"] * len(GENERATED_COLUMNS))
        insert_sql = (
            f"INSERT INTO generated_transactions ({', '.join(GENERATED_COLUMNS)}) "
            f"VALUES ({placeholders})"
        )
        def rows():
            for row in generated[GENERATED_COLUMNS].itertuples(index=False, name=None):
                yield (
                    str(row[0]),
                    int(row[1]),
                    str(row[2]),
                    float(row[3]),
                    float(row[4]),
                    float(row[5]),
                    *[float(value) for value in row[6:34]],
                    int(row[34]),
                )

        connection.executemany(insert_sql, rows())
        try:
            connection.execute("DELETE FROM transactions")
        except sqlite3.OperationalError:
            pass

    profile = {
        "dataset_path": str(dataset_path),
        "database_path": str(database_path),
        "days": days,
        "rows": target_rows,
        "fraud_rows": int(classes.sum()),
        "fraud_rate": round(float(classes.mean()), 6),
        "start_time": start.isoformat(),
    }
    (database_path.parent / "generated_week_profile.json").write_text(
        json.dumps(profile, indent=2), encoding="utf-8"
    )
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a week of similar credit-card transactions.")
    parser.add_argument("--dataset", type=Path, default=Path("creditcard.csv"))
    parser.add_argument("--database", type=Path, default=Path("data/fraud_analyst.sqlite3"))
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    result = generate_week(
        dataset_path=args.dataset,
        database_path=args.database,
        days=args.days,
        seed=args.seed,
        max_rows=args.max_rows,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
