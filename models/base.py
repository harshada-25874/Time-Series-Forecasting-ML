"""
Common forecasting model interface, evaluation metrics, sequence helpers, and persistence.

All six forecasting models return a unified ModelTrainingResult so training,
saving, reloading, prediction reuse, and downstream comparison work consistently.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger("time_series_forecasting.models")


@dataclass
class ModelTrainingResult:
    """Unified output returned by every forecasting model trainer."""

    model_key: str
    model_name: str
    model_family: str  # "statistical" | "tabular_ml" | "deep_learning"
    status: str  # "Trained" | "Failed"
    test_timestamps: pd.Series
    y_test: np.ndarray
    y_pred: np.ndarray
    train_timestamps: pd.Series
    y_train: np.ndarray
    metrics: Dict[str, Optional[float]]
    params: Dict[str, Any]
    training_time_seconds: float
    artifact_path: Optional[Path] = None
    history: Optional[Dict[str, List[float]]] = None
    feature_names: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Optional[float]]:
    """Compute real regression/forecasting evaluation metrics without hardcoded values."""
    y_t = np.asarray(y_true, dtype=float).ravel()
    y_p = np.asarray(y_pred, dtype=float).ravel()

    if len(y_t) == 0 or len(y_t) != len(y_p):
        return {
            "RMSE": None,
            "MAE": None,
            "MAPE (%)": None,
            "R2": None,
            "zero_actual_count": 0.0,
        }

    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))

    non_zero = np.abs(y_t) > 1e-8
    zero_count = int(len(y_t) - int(np.sum(non_zero)))
    mape = (
        float(np.mean(np.abs((y_t[non_zero] - y_p[non_zero]) / y_t[non_zero])) * 100.0)
        if np.any(non_zero)
        else None
    )

    r2 = float(r2_score(y_t, y_p)) if len(y_t) >= 2 and np.std(y_t) > 0 else None

    return {
        "RMSE": rmse,
        "MAE": mae,
        "MAPE (%)": mape,
        "R2": r2,
        "zero_actual_count": float(zero_count),
    }


def save_joblib_bundle(bundle: Dict[str, Any], path: Path) -> Path:
    """Persist a model artifact bundle safely to disk using joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_joblib_bundle(path: Path) -> Dict[str, Any]:
    """Load a previously saved joblib model artifact bundle."""
    if not path.is_file():
        raise FileNotFoundError(f"Saved model artifact not found: {path}")
    return joblib.load(path)


def prepare_sequence_datasets(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    lookback: int,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    MinMaxScaler,
    MinMaxScaler,
]:
    """
    Prepare 3D chronological sequences for LSTM/GRU without future-data leakage.

    Scalers are fitted exclusively on X_train and y_train. Test sequences use up to
    (lookback - 1) trailing rows from X_train_scaled as strictly historical context
    so all len(X_test) test targets receive aligned predictions.
    """
    if lookback < 1:
        raise ValueError("Lookback window must be at least 1.")
    if len(X_train) < lookback:
        raise ValueError(
            f"Training split has {len(X_train)} row(s), which is smaller than lookback={lookback}."
        )
    if len(X_test) < 1:
        raise ValueError("Test split is empty; at least 1 test row is required.")

    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()

    x_train_vals = X_train.to_numpy(dtype=float)
    x_test_vals = X_test.to_numpy(dtype=float)
    y_train_vals = y_train.to_numpy(dtype=float).reshape(-1, 1)
    y_test_vals = y_test.to_numpy(dtype=float)

    x_train_scaled = x_scaler.fit_transform(x_train_vals)
    x_test_scaled = x_scaler.transform(x_test_vals)
    y_train_scaled = y_scaler.fit_transform(y_train_vals).ravel()

    train_seqs_x = []
    train_seqs_y = []
    for i in range(lookback - 1, len(x_train_scaled)):
        train_seqs_x.append(x_train_scaled[i - lookback + 1 : i + 1])
        train_seqs_y.append(y_train_scaled[i])

    X_seq_train = np.asarray(train_seqs_x, dtype=np.float32)
    y_seq_train = np.asarray(train_seqs_y, dtype=np.float32)

    if lookback > 1:
        x_tail = np.vstack([x_train_scaled[-(lookback - 1) :], x_test_scaled])
    else:
        x_tail = x_test_scaled

    test_seqs_x = [
        x_tail[k : k + lookback]
        for k in range(len(x_test_scaled))
    ]
    X_seq_test = np.asarray(test_seqs_x, dtype=np.float32)

    return X_seq_train, y_seq_train, X_seq_test, y_test_vals, x_scaler, y_scaler


def build_sequence_inputs_for_inference(
    X_features: pd.DataFrame,
    x_scaler: MinMaxScaler,
    lookback: int,
    X_history: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """Transform 2D feature rows into 3D sequence tensors for saved LSTM/GRU inference."""
    x_scaled = x_scaler.transform(X_features.to_numpy(dtype=float))
    if lookback == 1:
        return np.asarray([x_scaled[k : k + 1] for k in range(len(x_scaled))], dtype=np.float32)

    if X_history is not None and len(X_history) >= (lookback - 1):
        hist_scaled = x_scaler.transform(X_history.iloc[-(lookback - 1) :].to_numpy(dtype=float))
        combined = np.vstack([hist_scaled, x_scaled])
        return np.asarray(
            [combined[k : k + lookback] for k in range(len(x_scaled))],
            dtype=np.float32,
        )

    if len(x_scaled) < lookback:
        raise ValueError(
            f"Need at least {lookback} feature rows (or {lookback - 1} historical rows) for lookback={lookback}."
        )
    return np.asarray(
        [x_scaled[i - lookback + 1 : i + 1] for i in range(lookback - 1, len(x_scaled))],
        dtype=np.float32,
    )


def utc_timestamp_str() -> str:
    """Return an ISO-8601 UTC timestamp string for saved artifact metadata."""
    return datetime.now(timezone.utc).isoformat()
