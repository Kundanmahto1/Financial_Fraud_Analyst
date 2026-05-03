from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from app.ml.autoencoder_torch import train_autoencoder
from app.ml.column_contract import MODEL_FEATURE_COLUMNS
from app.ml.dataset_features import add_training_features
from app.ml.track_batch import build_meta_feature_matrix
from app.ml.train_catalog import apply_sampling, build_estimator_catalog, fit_estimator, predict_scores
from app.ops.scoring_manifest import feature_schema_fingerprint


def require_package(module_name: str) -> Any:
    import importlib

    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise SystemExit(
            f"Missing dependency '{module_name}'. Install backend/requirements-ml.txt "
            "to run the full training pipeline."
        ) from exc


def _best_threshold(y_true: Any, scores: Any) -> tuple[float, dict[str, float]]:
    metrics = require_package("sklearn.metrics")
    precision, recall, thresholds = metrics.precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5, {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    f1_values = []
    for p, r in zip(precision[:-1], recall[:-1]):
        f1_values.append(2 * p * r / (p + r) if p + r else 0.0)

    best_index = max(range(len(f1_values)), key=f1_values.__getitem__)
    threshold = float(thresholds[best_index])
    return threshold, {
        "precision": round(float(precision[best_index]), 4),
        "recall": round(float(recall[best_index]), 4),
        "f1": round(float(f1_values[best_index]), 4),
    }


def _evaluate_model(name: str, y_true: Any, scores: Any, threshold: float) -> dict[str, Any]:
    metrics = require_package("sklearn.metrics")
    predictions = scores >= threshold
    return {
        "model": name,
        "auc_pr": round(float(metrics.average_precision_score(y_true, scores)), 4),
        "auc_roc": round(float(metrics.roc_auc_score(y_true, scores)), 4),
        "f1": round(float(metrics.f1_score(y_true, predictions)), 4),
        "recall": round(float(metrics.recall_score(y_true, predictions)), 4),
        "precision": round(
            float(metrics.precision_score(y_true, predictions, zero_division=0)), 4
        ),
        "threshold": round(float(threshold), 5),
    }


TREE_SHAP_MODELS = frozenset(
    {"Random Forest", "HistGradientBoosting", "XGBoost", "LightGBM"}
)


def train(
    dataset_path: Path,
    output_dir: Path,
    *,
    split_method: str = "stratified",
    sampling: str = "none",
    cv_folds: int = 0,
    skip_autoencoder: bool = False,
    skip_meta: bool = False,
    dataset_type: str = "kaggle_cc",
) -> dict[str, Any]:
    joblib = require_package("joblib")
    np = require_package("numpy")
    pd = require_package("pandas")
    model_selection = require_package("sklearn.model_selection")
    utils_class_weight = require_package("sklearn.utils.class_weight")

    # Resolve adapter for this dataset type
    adapter = None
    feature_cols = MODEL_FEATURE_COLUMNS
    label_col = "Class"
    try:
        from app.ml.datasets.registry import get_adapter
        adapter = get_adapter(dataset_type)
        feature_cols = adapter.feature_columns()
        label_col = adapter.label_column
    except (ImportError, ValueError):
        pass  # Fallback to legacy behavior

    df = pd.read_csv(dataset_path)

    # Normalize label column to 'Class'
    if label_col != "Class" and label_col in df.columns:
        df["Class"] = df[label_col].astype(int)
    if "Class" not in df.columns:
        raise SystemExit(f"Dataset must contain a '{label_col}' (or 'Class') column.")

    # Apply feature engineering
    if adapter is not None:
        df = adapter.add_training_features(df)
    else:
        df = add_training_features(df)
    y_all = df["Class"].to_numpy(dtype=int)

    # Determine temporal column for time split
    time_col = "Time"
    if adapter is not None:
        time_col = adapter.temporal_column
        # Ensure temporal column exists (may have been renamed)
        if time_col not in df.columns and "Time" in df.columns:
            time_col = "Time"

    split_method = split_method.strip().lower()
    if split_method == "time":
        ordered = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
        split_at = int(len(ordered) * 0.8)
        train_df = ordered.iloc[:split_at]
        test_df = ordered.iloc[split_at:]
    elif split_method == "stratified":
        idx = np.arange(len(df))
        idx_train, idx_test = model_selection.train_test_split(
            idx,
            test_size=0.2,
            stratify=y_all,
            random_state=42,
        )
        train_df = df.iloc[idx_train]
        test_df = df.iloc[idx_test]
    else:
        raise SystemExit("split_method must be 'stratified' or 'time'.")

    # Use adapter feature columns (may differ per dataset)
    available_cols = [c for c in feature_cols if c in train_df.columns]
    if len(available_cols) < len(feature_cols):
        missing = set(feature_cols) - set(available_cols)
        print(f"Warning: {len(missing)} feature columns missing from data: {missing}")
    feature_cols_actual = available_cols

    x_train = train_df[feature_cols_actual].to_numpy(dtype=float)
    y_train = train_df["Class"].to_numpy(dtype=int)
    x_test = test_df[feature_cols_actual].to_numpy(dtype=float)
    y_test = test_df["Class"].to_numpy(dtype=int)

    x_normal_pre_smote = train_df[train_df["Class"] == 0][feature_cols_actual].to_numpy(
        dtype=float
    )

    x_train, y_train = apply_sampling(x_train, y_train, sampling)
    sample_weight = utils_class_weight.compute_sample_weight("balanced", y_train)

    catalog = build_estimator_catalog(x_train=x_train, y_train=y_train, random_state=42)

    benchmark: list[dict[str, Any]] = []
    best_name = ""
    best_model: Any = None
    best_score = -1.0
    best_threshold = 0.5

    for name, factory in catalog.items():
        estimator = factory()
        fit_estimator(name, estimator, x_train, y_train, sample_weight)
        scores = predict_scores(estimator, x_test)
        threshold, threshold_metrics = _best_threshold(y_test, scores)
        result = _evaluate_model(name, y_test, scores, threshold)
        result.update({"best_threshold_metrics": threshold_metrics})
        benchmark.append(result)

        if result["auc_pr"] > best_score:
            best_score = float(result["auc_pr"])
            best_name = name
            best_model = estimator
            best_threshold = threshold

    metrics = require_package("sklearn.metrics")

    cv_block: dict[str, Any] | None = None
    if cv_folds > 1 and best_name != "Isolation Forest":
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        template = catalog[best_name]()
        try:
            oof = cross_val_predict(
                template,
                x_train,
                y_train,
                cv=skf,
                method="predict_proba",
                n_jobs=-1,
            )
            if oof.ndim > 1:
                oof = oof[:, 1]
            cv_auc_pr = float(metrics.average_precision_score(y_train, oof))
            cv_block = {
                "folds": cv_folds,
                "mean_auc_pr_oof": round(cv_auc_pr, 4),
            }
        except Exception as exc:
            cv_block = {"folds": cv_folds, "error": str(exc)}

    final_model: Any
    calibration_applied = False
    if best_name == "Isolation Forest":
        final_model = best_model
    else:
        final_model = CalibratedClassifierCV(
            estimator=catalog[best_name](),
            cv=3,
            method="isotonic",
        )
        if best_name == "HistGradientBoosting":
            final_model.fit(x_train, y_train, sample_weight=sample_weight)
        else:
            final_model.fit(x_train, y_train)
        calibration_applied = True

    selected_scores = predict_scores(final_model, x_test)
    selected_threshold, _ = _best_threshold(y_test, selected_scores)
    selected_result = _evaluate_model(
        "Selected Model (calibrated)" if calibration_applied else "Selected Model",
        y_test,
        selected_scores,
        selected_threshold,
    )

    normal = train_df[train_df["Class"] == 0][feature_cols_actual]
    if normal.empty:
        normal = df[df["Class"] == 0][feature_cols_actual]
    z = (normal - normal.mean()) / normal.std().replace(0, 1)
    normal_anomaly = z.abs().mean(axis=1)

    ae_stats: dict[str, Any] | None = None
    if not skip_autoencoder and len(x_normal_pre_smote) >= 100:
        ae_stats = train_autoencoder(x_normal_pre_smote, output_dir, epochs=22, batch_size=512)

    ae_norm_train: np.ndarray | None = None
    if not skip_autoencoder and ae_stats:
        from app.ml.autoencoder_torch import TorchAutoencoderScorer

        ae_scorer = TorchAutoencoderScorer(output_dir)
        if ae_scorer.available:
            ae_norm_train = ae_scorer.batch_norm_0_1(x_train)

    meta_trained = False
    if not skip_meta:
        sup_proba = predict_scores(final_model, x_train)
        thr_for_meta = float(selected_threshold)
        meta_df = pd.DataFrame(x_train, columns=feature_cols_actual)
        X_meta = build_meta_feature_matrix(
            meta_df,
            sup_proba,
            thr_for_meta,
            ae_norm_train,
        )
        y_meta = y_train
        max_rows = 80_000
        if X_meta.shape[0] > max_rows:
            rng = np.random.default_rng(42)
            pick = rng.choice(X_meta.shape[0], size=max_rows, replace=False)
            X_meta = X_meta[pick]
            y_meta = y_meta[pick]

        from sklearn.neural_network import MLPClassifier

        if X_meta.shape[0] >= 64:
            meta = MLPClassifier(
                hidden_layer_sizes=(16, 8),
                max_iter=600,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.1,
            )
            meta.fit(X_meta, y_meta)
            joblib.dump(
                {"model": meta, "meta_version": 2, "threshold_ref": thr_for_meta},
                output_dir / "meta_learner.joblib",
            )
            meta_trained = True

    model_stats: dict[str, Any] = {
        "primary_metric": "AUC-PR",
        "dataset_type": dataset_type,
        "split_method": split_method,
        "sampling": sampling,
        "feature_schema_hash": adapter.feature_schema_fingerprint() if adapter else feature_schema_fingerprint(),
        "training_completed_at": datetime.now(timezone.utc).isoformat(),
        "selected_model": best_name,
        "calibration_applied": calibration_applied,
        "cross_validation": cv_block,
        "autoencoder": ae_stats,
        "meta_learner_trained": meta_trained,
        "selected_models": [
            best_name,
            "Torch autoencoder (if trained)",
            "Sequence track (heuristic + meta)",
            "Feature-interaction track",
        ],
        "threshold": round(float(selected_threshold), 5),
        "benchmark": sorted(benchmark, key=lambda item: item["auc_pr"], reverse=True),
        "selected_result": selected_result,
        "dataset_profile": {
            "rows": int(len(df)),
            "fraud_rows": int(y_all.sum()),
            "fraud_rate": round(float(y_all.mean()), 6),
            "duration_seconds": round(float(df[time_col].max() - df[time_col].min()), 2) if time_col in df.columns else 0.0,
            "amount_mean": round(float(df["Amount" if "Amount" in df.columns else "amount"].mean()), 4),
            "amount_std": round(float(df["Amount" if "Amount" in df.columns else "amount"].std()), 4),
        },
    }

    shap_estimator = best_model if best_name in TREE_SHAP_MODELS else None

    artifact = {
        "model": final_model,
        "selected_model": best_name,
        "feature_columns": feature_cols_actual,
        "threshold": float(selected_threshold),
        "normal_profile": {
            "mean": normal.mean().to_dict(),
            "std": normal.std().replace(0, 1).to_dict(),
            "p95": float(np.quantile(normal_anomaly, 0.95)),
            "p999": float(np.quantile(normal_anomaly, 0.999)),
        },
        "model_stats": model_stats,
        "shap_estimator": shap_estimator,
        "calibration_applied": calibration_applied,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_dir / "fraud_model.joblib")
    (output_dir / "model_stats.json").write_text(
        json.dumps(model_stats, indent=2), encoding="utf-8"
    )
    return model_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fraud detection models.")
    parser.add_argument("--dataset", type=Path, default=Path("creditcard.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--dataset-type",
        default="kaggle_cc",
        help="Dataset adapter to use (kaggle_cc, paysim, etc.).",
    )
    parser.add_argument(
        "--split",
        choices=("stratified", "time"),
        default="stratified",
        help="stratified: random stratified split (default). time: sort by temporal column, first 80%% train.",
    )
    parser.add_argument(
        "--sampling",
        choices=("none", "smote", "smotetomek"),
        default="none",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=0,
        help="If >1, report OOF AUC-PR on training for the winning model family (skips Isolation Forest).",
    )
    parser.add_argument("--skip-autoencoder", action="store_true")
    parser.add_argument("--skip-meta", action="store_true")
    args = parser.parse_args()

    result = train(
        args.dataset,
        args.output_dir,
        split_method=args.split,
        sampling=args.sampling,
        cv_folds=args.cv_folds,
        skip_autoencoder=args.skip_autoencoder,
        skip_meta=args.skip_meta,
        dataset_type=args.dataset_type,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
