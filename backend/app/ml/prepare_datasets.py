"""Prepare datasets: download, time-split, and validate for training + streaming.

Usage:
    python -m app.ml.prepare_datasets --dataset-type kaggle_cc --raw-path ../creditcard.csv
    python -m app.ml.prepare_datasets --dataset-type paysim --download
    python -m app.ml.prepare_datasets --dataset-type ieee_cis --download
    # IEEE-CIS: if the competition CLI download is unavailable, point at an extracted folder
    # that contains train_transaction.csv (and optionally train_identity.csv):
    python -m app.ml.prepare_datasets --dataset-type ieee_cis --raw-path ../ieee-fraud-detection
    python -m app.ml.prepare_datasets --dataset-type baf --download
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger("fraud_analyst.prepare")


KAGGLE_DATASETS = {
    "paysim": "ealaxi/paysim1",
    "baf": "sgpjesus/bank-account-fraud-dataset-neurips-2022",
}

KAGGLE_CSV_NAMES = {
    "paysim": "PS_20174392719_1491204439457_log.csv",
    "ieee_cis": "train_transaction.csv",
    "baf": "Base.csv",
}

KAGGLE_COMPETITIONS = {
    "ieee_cis": "ieee-fraud-detection",
}


def download_dataset(dataset_type: str, target_dir: Path) -> Path:
    """Download a dataset from Kaggle using kagglehub."""
    if dataset_type not in KAGGLE_DATASETS and dataset_type not in KAGGLE_COMPETITIONS:
        raise ValueError(f"No Kaggle download configured for '{dataset_type}'")

    try:
        import kagglehub
    except ImportError:
        raise SystemExit(
            "kagglehub is required for downloads. Install: pip install kagglehub"
        )

    if dataset_type in KAGGLE_COMPETITIONS:
        slug = KAGGLE_COMPETITIONS[dataset_type]
        logger.info("Downloading %s from Kaggle competition (%s)...", dataset_type, slug)
        downloaded_path = Path(kagglehub.competition_download(slug))
    else:
        slug = KAGGLE_DATASETS[dataset_type]
        logger.info("Downloading %s from Kaggle dataset (%s)...", dataset_type, slug)
        downloaded_path = Path(kagglehub.dataset_download(slug))
    logger.info("Downloaded to: %s", downloaded_path)

    # Find the actual CSV
    csv_name = KAGGLE_CSV_NAMES.get(dataset_type)
    if csv_name:
        candidate = downloaded_path / csv_name
        if candidate.exists():
            return candidate
        matches = list(downloaded_path.rglob(csv_name))
        if matches:
            return matches[0]

    # Fallback: find first CSV
    csvs = list(downloaded_path.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {downloaded_path}")
    return csvs[0]


def prepare(dataset_type: str, raw_path: Path, output_base: Path, train_ratio: float = 0.80) -> None:
    from app.ml.datasets.registry import get_adapter

    adapter = get_adapter(dataset_type)
    output_dir = output_base / adapter.name

    logger.info("=" * 60)
    logger.info("Preparing: %s (%s)", adapter.display_name, adapter.name)
    logger.info("Raw path:  %s", raw_path)
    logger.info("Output:    %s", output_dir)
    logger.info("Train ratio: %.0f%%", train_ratio * 100)
    logger.info("=" * 60)

    result = adapter.load_and_split(raw_path, output_dir, train_ratio=train_ratio)

    # Validate no overlap
    logger.info("Validating no row overlap between train and stream...")
    ok = adapter.validate_no_overlap(result.train_path, result.stream_path)
    if not ok:
        logger.error("FATAL: Data leakage detected! Aborting.")
        sys.exit(1)

    # Save split metadata
    meta = {
        "dataset_type": result.dataset_type,
        "display_name": adapter.display_name,
        "train_path": str(result.train_path),
        "stream_path": str(result.stream_path),
        "train_rows": result.train_rows,
        "stream_rows": result.stream_rows,
        "train_fraud": result.train_fraud,
        "stream_fraud": result.stream_fraud,
        "train_fraud_rate": result.train_fraud_rate,
        "stream_fraud_rate": result.stream_fraud_rate,
        "temporal_split_point": result.temporal_split_point,
        "stream_duration": result.stream_duration_description,
        "feature_columns": adapter.feature_columns(),
        "feature_schema_hash": adapter.feature_schema_fingerprint(),
    }
    meta_path = output_dir / "split_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    logger.info("-" * 60)
    logger.info("SPLIT COMPLETE")
    logger.info("  Train:  %d rows (%d fraud, rate=%.4f%%)",
                result.train_rows, result.train_fraud, result.train_fraud_rate * 100)
    logger.info("  Stream: %d rows (%d fraud, rate=%.4f%%)",
                result.stream_rows, result.stream_fraud, result.stream_fraud_rate * 100)
    logger.info("  Split:  %s", result.temporal_split_point)
    logger.info("  Stream duration: %s", result.stream_duration_description)
    logger.info("  Metadata: %s", meta_path)
    logger.info("-" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare fraud detection datasets.")
    parser.add_argument(
        "--dataset-type",
        required=True,
        help="Adapter name (kaggle_cc, paysim, etc.)",
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=None,
        help="Path to the raw CSV file. Required unless --download is used.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the dataset from Kaggle before preparing.",
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=None,
        help="Base output directory (default: data/domains/).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.80,
        help="Fraction of data for training (default: 0.80).",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[3]
    output_base = args.output_base or (project_root / "data" / "domains")

    raw_path = args.raw_path
    if args.download:
        raw_path = download_dataset(args.dataset_type, output_base)
        logger.info("Using downloaded file: %s", raw_path)
    elif raw_path is None:
        parser.error("Either --raw-path or --download is required.")

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")

    prepare(args.dataset_type, raw_path, output_base, args.train_ratio)


if __name__ == "__main__":
    main()
