"""Estimator catalog and score helpers for fraud training."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def apply_sampling(
    x_train: np.ndarray,
    y_train: np.ndarray,
    method: str,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    method = method.strip().lower()
    if method in {"", "none"}:
        return x_train, y_train
    if method == "smote":
        from imblearn.over_sampling import SMOTE

        return SMOTE(random_state=random_state).fit_resample(x_train, y_train)
    if method == "smotetomek":
        from imblearn.combine import SMOTETomek

        return SMOTETomek(random_state=random_state).fit_resample(x_train, y_train)
    raise ValueError(f"Unknown sampling method: {method}")


def predict_scores(estimator: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(x)[:, 1].astype(np.float64)
    if hasattr(estimator, "decision_function"):
        s = estimator.decision_function(x)
        if s.ndim > 1:
            s = s[:, 1] if s.shape[1] > 1 else s.ravel()
        s = s.astype(np.float64)
        # squash to (0,1) for PR curve consistency
        return 1.0 / (1.0 + np.exp(-np.clip(s, -20, 20)))
    if hasattr(estimator, "score_samples"):
        return (-estimator.score_samples(x)).astype(np.float64)
    pred = estimator.predict(x)
    return pred.astype(np.float64)


def build_estimator_catalog(
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> dict[str, Callable[[], Any]]:
    from sklearn import ensemble, linear_model, pipeline, preprocessing

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    spw = neg / max(pos, 1)

    catalog: dict[str, Callable[[], Any]] = {
        "Logistic Regression": lambda: pipeline.make_pipeline(
            preprocessing.StandardScaler(),
            linear_model.LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
                solver="lbfgs",
            ),
        ),
        "HistGradientBoosting": lambda: ensemble.HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.08,
            l2_regularization=0.08,
            max_leaf_nodes=31,
            random_state=random_state,
        ),
        "SGD Classifier": lambda: pipeline.make_pipeline(
            preprocessing.StandardScaler(),
            linear_model.SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=1e-4,
                max_iter=2000,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
    }
    
    if len(x_train) <= 1_000_000:
        catalog["Random Forest"] = lambda: ensemble.RandomForestClassifier(
            n_estimators=90,
            max_depth=13,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
        catalog["Isolation Forest"] = lambda: ensemble.IsolationForest(
            n_estimators=120,
            contamination=min(max(float(y_train.mean()), 0.001), 0.5),
            random_state=random_state,
            n_jobs=-1,
        )

    try:
        from xgboost import XGBClassifier

        catalog["XGBoost"] = lambda: XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.08,
            objective="binary:logistic",
            eval_metric="aucpr",
            scale_pos_weight=float(spw),
            random_state=random_state,
            n_jobs=-1,
        )
    except ImportError:
        pass

    try:
        from lightgbm import LGBMClassifier

        catalog["LightGBM"] = lambda: LGBMClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.08,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
    except ImportError:
        pass

    return catalog


def fit_estimator(
    name: str,
    estimator: Any,
    x_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray | None,
) -> None:
    if name == "HistGradientBoosting" and sample_weight is not None:
        estimator.fit(x_train, y_train, sample_weight=sample_weight)
    elif name == "Isolation Forest":
        estimator.fit(x_train)
    else:
        estimator.fit(x_train, y_train)
