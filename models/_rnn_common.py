"""
Shared TensorFlow/Keras recurrent sequence training, persistence, and inference helper.

Used by models/lstm_model.py and models/gru_model.py to avoid duplicating sequence
preparation, train-only scaling, training loops, and model saving/reloading.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from models.base import (
    ModelTrainingResult,
    build_sequence_inputs_for_inference,
    compute_forecast_metrics,
    load_joblib_bundle,
    prepare_sequence_datasets,
    save_joblib_bundle,
    utc_timestamp_str,
)


def train_keras_rnn_model(
    model_key: str,
    model_name: str,
    rnn_type: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    train_timestamps: pd.Series,
    test_timestamps: pd.Series,
    lookback: int = 10,
    units: int = 48,
    dropout: float = 0.15,
    epochs: int = 25,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    random_state: int = 42,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
    save_dir: Optional[Path] = None,
) -> ModelTrainingResult:
    """Train a reproducible TensorFlow/Keras LSTM or GRU forecasting network."""
    import tensorflow as tf  # Lazy import so non-DL pages stay fast

    tf.keras.backend.clear_session()
    np.random.seed(int(random_state))
    tf.keras.utils.set_random_seed(int(random_state))

    effective_lookback = min(int(lookback), max(1, len(X_train) - 1))
    if effective_lookback < 1:
        raise ValueError("Insufficient training rows to construct sequence windows.")

    (
        X_seq_train,
        y_seq_train,
        X_seq_test,
        y_te,
        x_scaler,
        y_scaler,
    ) = prepare_sequence_datasets(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        lookback=effective_lookback,
    )

    n_features = X_seq_train.shape[2]
    layer_cls = tf.keras.layers.LSTM if rnn_type == "LSTM" else tf.keras.layers.GRU

    start_time = time.perf_counter()
    network = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(effective_lookback, n_features)),
            layer_cls(int(units), return_sequences=False),
            tf.keras.layers.Dropout(float(dropout)),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1),
        ]
    )
    network.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(learning_rate)),
        loss="mse",
        metrics=["mae"],
    )

    # Use explicit chronological validation split if provided, else tail of X_seq_train (never X_test)
    use_external_val = X_val is not None and y_val is not None and len(X_val) > 0
    val_data = None
    if use_external_val:
        x_val_scaled = x_scaler.transform(X_val.to_numpy(dtype=float))
        y_val_scaled = y_scaler.transform(y_val.to_numpy(dtype=float).reshape(-1, 1)).ravel()
        if effective_lookback > 1:
            x_train_scaled_full = x_scaler.transform(X_train.to_numpy(dtype=float))
            x_val_tail = np.vstack([x_train_scaled_full[-(effective_lookback - 1) :], x_val_scaled])
        else:
            x_val_tail = x_val_scaled
        X_seq_val = np.asarray(
            [x_val_tail[k : k + effective_lookback] for k in range(len(x_val_scaled))],
            dtype=np.float32,
        )
        y_seq_val = np.asarray(y_val_scaled, dtype=np.float32)
        val_data = (X_seq_val, y_seq_val)

    use_val = use_external_val or len(X_seq_train) >= 20
    monitor_metric = "val_loss" if use_val else "loss"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor_metric,
            patience=max(3, int(epochs) // 5),
            restore_best_weights=True,
        )
    ]

    fit_kwargs: Dict[str, Any] = {
        "x": X_seq_train,
        "y": y_seq_train,
        "epochs": int(epochs),
        "batch_size": min(int(batch_size), max(1, len(X_seq_train))),
        "shuffle": False,  # Preserve chronological order inside training
        "callbacks": callbacks,
        "verbose": 0,
    }
    if use_external_val and val_data is not None:
        fit_kwargs["validation_data"] = val_data
    elif use_val:
        fit_kwargs["validation_split"] = 0.15

    fit_history = network.fit(**fit_kwargs)

    y_pred_scaled = network.predict(X_seq_test, verbose=0).reshape(-1, 1)
    y_pred = y_scaler.inverse_transform(y_pred_scaled).ravel()
    elapsed = time.perf_counter() - start_time

    y_tr = np.asarray(y_train, dtype=float).ravel()
    metrics = compute_forecast_metrics(y_te, y_pred)
    feature_names = [str(c) for c in X_train.columns]
    history_dict: Dict[str, List[float]] = {
        key: [float(v) for v in vals]
        for key, vals in fit_history.history.items()
    }

    params: Dict[str, Any] = {
        "architecture": rnn_type,
        "lookback": effective_lookback,
        "units": int(units),
        "dropout": float(dropout),
        "epochs_requested": int(epochs),
        "epochs_completed": len(history_dict.get("loss", [])),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "random_state": int(random_state),
    }

    artifact_path: Optional[Path] = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        keras_path = save_dir / f"{model_key}_network.keras"
        network.save(keras_path)
        artifact_path = save_dir / f"{model_key}_model.joblib"
        save_joblib_bundle(
            {
                "model_key": model_key,
                "model_name": model_name,
                "model_family": "deep_learning",
                "keras_model_path": str(keras_path),
                "x_scaler": x_scaler,
                "y_scaler": y_scaler,
                "lookback": effective_lookback,
                "feature_names": feature_names,
                "params": params,
                "metrics": metrics,
                "trained_at_utc": utc_timestamp_str(),
            },
            artifact_path,
        )

    notes = [
        f"Prepared 3D sequences of shape (samples, {effective_lookback}, {n_features}) with train-only MinMaxScaler.",
        f"Trained {rnn_type}({units} units) for {params['epochs_completed']} epoch(s) with shuffle=False.",
    ]
    if effective_lookback != int(lookback):
        notes.append(
            f"Adjusted lookback from {lookback} to {effective_lookback} to fit available training rows."
        )

    return ModelTrainingResult(
        model_key=model_key,
        model_name=model_name,
        model_family="deep_learning",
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
        history=history_dict,
        feature_names=feature_names,
        notes=notes,
    )


def predict_keras_rnn_artifact(
    artifact_path: Path,
    X_input: pd.DataFrame,
    X_history: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """Reload a saved Keras LSTM/GRU model bundle and predict on X_input."""
    import tensorflow as tf

    bundle = load_joblib_bundle(artifact_path)
    keras_path = Path(bundle["keras_model_path"])
    if not keras_path.is_file():
        raise FileNotFoundError(f"Saved Keras network file not found: {keras_path}")

    network = tf.keras.models.load_model(keras_path)
    feature_names = bundle.get("feature_names")
    X_aligned = X_input[feature_names] if feature_names else X_input
    X_hist_aligned = (
        X_history[feature_names] if (X_history is not None and feature_names) else X_history
    )

    seq_x = build_sequence_inputs_for_inference(
        X_features=X_aligned,
        x_scaler=bundle["x_scaler"],
        lookback=int(bundle["lookback"]),
        X_history=X_hist_aligned,
    )
    preds_scaled = network.predict(seq_x, verbose=0).reshape(-1, 1)
    return bundle["y_scaler"].inverse_transform(preds_scaled).ravel()
