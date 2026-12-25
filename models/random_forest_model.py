"""
Random Forest Regressor forecasting model using Scikit-learn.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from models.base import (
    ModelTrainingResult,
    compute_forecast_metrics,
    load_joblib_bundle,
    save_joblib_bundle,
    utc_timestamp_str,
)

MODEL_KEY = "random_forest"
MODEL_NAME = "Random Forest"
MODEL_FAMILY = "tabular_ml"


def train_random_forest_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    train_timestamps: pd.Series,
    test_timestamps: pd.Series,
    n_estimators: int = 200,
    max_depth: Optional[int] = 10,
    min_samples_split: int = 2,
    random_state: int = 42,
    save_dir: Optional[Path] = None,
) -> ModelTrainingResult:
    """Train a Scikit-learn RandomForestRegressor on X_train and predict X_test."""
    if X_train.empty or X_test.empty:
        raise ValueError("Random Forest requires non-empty X_train and X_test matrices.")

    resolved_depth = None if (max_depth is None or int(max_depth) <= 0) else int(max_depth)

    start_time = time.perf_counter()
    model = RandomForestRegressor(
        n_estimators=int(n_estimators),
        max_depth=resolved_depth,
        min_samples_split=int(min_samples_split),
        random_state=int(random_state),
        n_jobs=-1,
    )
    y_tr = np.asarray(y_train, dtype=float).ravel()
    y_te = np.asarray(y_test, dtype=float).ravel()

    model.fit(X_train, y_tr)
    y_pred = np.asarray(model.predict(X_test), dtype=float).ravel()
    elapsed = time.perf_counter() - start_time

    metrics = compute_forecast_metrics(y_te, y_pred)
    feature_names = [str(c) for c in X_train.columns]
    params: Dict[str, Any] = {
        "n_estimators": int(n_estimators),
        "max_depth": resolved_depth,
        "min_samples_split": int(min_samples_split),
        "random_state": int(random_state),
    }

    artifact_path: Optional[Path] = None
    if save_dir is not None:
        artifact_path = save_dir / f"{MODEL_KEY}_model.joblib"
        save_joblib_bundle(
            {
                "model_key": MODEL_KEY,
                "model_name": MODEL_NAME,
                "model_family": MODEL_FAMILY,
                "estimator": model,
                "feature_names": feature_names,
                "params": params,
                "metrics": metrics,
                "trained_at_utc": utc_timestamp_str(),
            },
            artifact_path,
        )

    return ModelTrainingResult(
        model_key=MODEL_KEY,
        model_name=MODEL_NAME,
        model_family=MODEL_FAMILY,
        status="Trained",
        test_timestamps=test_timestamps.reset_index(drop=True),
        y_test=y_te,
        y_pred=y_pred,
        train_timestamps=train_timestamps.reset_index(drop=True),
        y_train=y_tr,
        metrics=metrics,
        params=params,
        training_time_seconds=elapsed,
        artifact_path=artifact_path,
        feature_names=feature_names,
        notes=[
            f"Trained RandomForestRegressor(n_estimators={n_estimators}, max_depth={resolved_depth}, seed={random_state})."
        ],
    )


def predict_random_forest(artifact_path: Path, X_input: pd.DataFrame) -> np.ndarray:
    """Reload a saved Random Forest model and generate predictions for X_input."""
    bundle = load_joblib_bundle(artifact_path)
    estimator = bundle["estimator"]
    feature_names = bundle.get("feature_names")
    X_aligned = X_input[feature_names] if feature_names else X_input
    return np.asarray(estimator.predict(X_aligned), dtype=float).ravel()
