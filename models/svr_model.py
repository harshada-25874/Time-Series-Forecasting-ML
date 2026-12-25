"""
Support Vector Regression (SVR) forecasting model using Scikit-learn.

Uses an internal StandardScaler pipeline fitted strictly on X_train so feature scaling
is guaranteed without future-data leakage.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from models.base import (
    ModelTrainingResult,
    compute_forecast_metrics,
    load_joblib_bundle,
    save_joblib_bundle,
    utc_timestamp_str,
)

MODEL_KEY = "svr"
MODEL_NAME = "SVR"
MODEL_FAMILY = "tabular_ml"
SUPPORTED_KERNELS: tuple[str, ...] = ("rbf", "linear", "poly", "sigmoid")


def train_svr_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    train_timestamps: pd.Series,
    test_timestamps: pd.Series,
    kernel: str = "rbf",
    C: float = 10.0,
    epsilon: float = 0.1,
    gamma: str = "scale",
    save_dir: Optional[Path] = None,
) -> ModelTrainingResult:
    """Train a Scikit-learn SVR pipeline with StandardScaler on X_train and predict X_test."""
    if kernel not in SUPPORTED_KERNELS:
        raise ValueError(f"Unsupported SVR kernel '{kernel}'. Choose from {SUPPORTED_KERNELS}.")
    if X_train.empty or X_test.empty:
        raise ValueError("SVR requires non-empty X_train and X_test matrices.")

    start_time = time.perf_counter()
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("svr", SVR(kernel=kernel, C=float(C), epsilon=float(epsilon), gamma=gamma)),
        ]
    )
    y_tr = np.asarray(y_train, dtype=float).ravel()
    y_te = np.asarray(y_test, dtype=float).ravel()

    pipeline.fit(X_train, y_tr)
    y_pred = np.asarray(pipeline.predict(X_test), dtype=float).ravel()
    elapsed = time.perf_counter() - start_time

    metrics = compute_forecast_metrics(y_te, y_pred)
    feature_names = [str(c) for c in X_train.columns]
    params: Dict[str, Any] = {
        "kernel": kernel,
        "C": float(C),
        "epsilon": float(epsilon),
        "gamma": gamma,
        "scaler": "StandardScaler (Pipeline)",
    }

    artifact_path: Optional[Path] = None
    if save_dir is not None:
        artifact_path = save_dir / f"{MODEL_KEY}_model.joblib"
        save_joblib_bundle(
            {
                "model_key": MODEL_KEY,
                "model_name": MODEL_NAME,
                "model_family": MODEL_FAMILY,
                "estimator": pipeline,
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
            f"Fitted StandardScaler + SVR(kernel='{kernel}', C={C}, epsilon={epsilon}) strictly on X_train."
        ],
    )


def predict_svr(artifact_path: Path, X_input: pd.DataFrame) -> np.ndarray:
    """Reload a saved SVR pipeline and generate predictions for X_input."""
    bundle = load_joblib_bundle(artifact_path)
    estimator = bundle["estimator"]
    feature_names = bundle.get("feature_names")
    X_aligned = X_input[feature_names] if feature_names else X_input
    return np.asarray(estimator.predict(X_aligned), dtype=float).ravel()
