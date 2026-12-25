"""
LSTM (Long Short-Term Memory) forecasting model using TensorFlow/Keras.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from models._rnn_common import predict_keras_rnn_artifact, train_keras_rnn_model
from models.base import ModelTrainingResult

MODEL_KEY = "lstm"
MODEL_NAME = "LSTM"
MODEL_FAMILY = "deep_learning"


def train_lstm_model(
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
    """Train a TensorFlow/Keras LSTM model on 3D sequential training windows."""
    return train_keras_rnn_model(
        model_key=MODEL_KEY,
        model_name=MODEL_NAME,
        rnn_type="LSTM",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        train_timestamps=train_timestamps,
        test_timestamps=test_timestamps,
        lookback=lookback,
        units=units,
        dropout=dropout,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        random_state=random_state,
        X_val=X_val,
        y_val=y_val,
        save_dir=save_dir,
    )


def predict_lstm(
    artifact_path: Path,
    X_input: pd.DataFrame,
    X_history: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """Reload a saved LSTM model and generate predictions."""
    return predict_keras_rnn_artifact(
        artifact_path=artifact_path,
        X_input=X_input,
        X_history=X_history,
    )
