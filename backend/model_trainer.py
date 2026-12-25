"""
Reusable model training orchestrator, input preparer, and saved-model inference loader.

Ensures each model family receives the appropriate chronological feature preparation
without future-data leakage:
- ARIMA receives strictly univariate chronological y_train / y_test.
- SVR, Random Forest, and XGBoost receive leakage-safe 2D feature matrices (X_train, X_test).
- LSTM and GRU receive 3D sequential windows prepared inside their model modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.feature_engineering import (
    FeatureEngineeringConfig,
    FeatureEngineeringResult,
    generate_features,
    get_available_numeric_predictors,
)
from backend.preprocessing import (
    PreprocessingConfig,
    PreprocessingResult,
    run_preprocessing_pipeline,
)
from models import (
    ModelTrainingResult,
    predict_arima,
    predict_gru,
    predict_lstm,
    predict_random_forest,
    predict_svr,
    predict_xgboost,
    train_arima_model,
    train_gru_model,
    train_lstm_model,
    train_random_forest_model,
    train_svr_model,
    train_xgboost_model,
)
from models.base import load_joblib_bundle


@dataclass(frozen=True)
class ModelSpec:
    """Catalog metadata for a supported forecasting algorithm."""

    key: str
    display_name: str
    library: str
    family: str
    description: str


MODEL_CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="arima",
        display_name="ARIMA",
        library="Statsmodels",
        family="statistical",
        description="Autoregressive Integrated Moving Average on univariate chronological target series.",
    ),
    ModelSpec(
        key="svr",
        display_name="Support Vector Regression (SVR)",
        library="Scikit-learn",
        family="tabular_ml",
        description="Kernel-based regression with internal StandardScaler pipeline.",
    ),
    ModelSpec(
        key="random_forest",
        display_name="Random Forest Regressor",
        library="Scikit-learn",
        family="tabular_ml",
        description="Ensemble of decision trees trained on engineered lag, rolling, and date features.",
    ),
    ModelSpec(
        key="xgboost",
        display_name="XGBoost Regressor",
        library="XGBoost",
        family="tabular_ml",
        description="Gradient boosted decision trees for nonlinear tabular time-series forecasting.",
    ),
    ModelSpec(
        key="lstm",
        display_name="LSTM",
        library="TensorFlow / Keras",
        family="deep_learning",
        description="Long Short-Term Memory recurrent network trained on 3D chronological sequences.",
    ),
    ModelSpec(
        key="gru",
        display_name="GRU",
        library="TensorFlow / Keras",
        family="deep_learning",
        description="Gated Recurrent Unit network trained on 3D chronological sequences.",
    ),
)

MODEL_BY_KEY: Dict[str, ModelSpec] = {spec.key: spec for spec in MODEL_CATALOG}


@dataclass(frozen=True)
class TrainingHyperparameters:
    """Hyperparameters across all six supported models."""

    random_state: int = 42
    # ARIMA
    arima_auto: bool = True
    arima_p: int = 1
    arima_d: int = 1
    arima_q: int = 1
    # SVR
    svr_kernel: str = "rbf"
    svr_c: float = 10.0
    svr_epsilon: float = 0.1
    svr_gamma: str = "scale"
    # Random Forest
    rf_n_estimators: int = 200
    rf_max_depth: Optional[int] = 10
    rf_min_samples_split: int = 2
    # XGBoost
    xgb_n_estimators: int = 200
    xgb_learning_rate: float = 0.05
    xgb_max_depth: int = 5
    xgb_subsample: float = 0.9
    # LSTM / GRU
    rnn_lookback: int = 10
    rnn_units: int = 48
    rnn_dropout: float = 0.15
    rnn_epochs: int = 25
    rnn_batch_size: int = 32
    rnn_learning_rate: float = 0.001


@dataclass
class PreparedTrainingData:
    """Prepared chronological inputs separated cleanly for statistical vs ML/DL models."""

    date_column: str
    target_column: str
    # Univariate split for statistical models (ARIMA)
    uni_train_y: pd.Series
    uni_test_y: pd.Series
    uni_train_timestamps: pd.Series
    uni_test_timestamps: pd.Series
    # Engineered feature split for ML & DL models
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    ml_train_timestamps: pd.Series
    ml_test_timestamps: pd.Series
    preparation_notes: List[str] = field(default_factory=list)


def prepare_model_inputs(
    active_df: Optional[pd.DataFrame],
    date_column: str,
    target_column: str,
    preprocessed_df: Optional[pd.DataFrame] = None,
    preprocessing_result: Optional[PreprocessingResult] = None,
    fe_result: Optional[FeatureEngineeringResult] = None,
    train_ratio: float = 0.80,
) -> PreparedTrainingData:
    """
    Prepare algorithm-appropriate chronological splits without modifying stored DataFrames.

    - Statistical models (ARIMA) use univariate y_train / y_test from preprocessing.
    - Tabular ML & Deep Learning models use engineered (X_train, y_train, X_test, y_test).
    """
    notes: List[str] = []

    if preprocessing_result is not None and preprocessed_df is not None:
        clean_df = preprocessed_df.copy(deep=True)
        train_df = preprocessing_result.train_df.copy(deep=True)
        test_df = preprocessing_result.test_df.copy(deep=True)
        cutoff_ts = preprocessing_result.split_cutoff_timestamp
        notes.append("Using preprocessed dataset and chronological split from Data Preprocessing.")
    elif preprocessed_df is not None:
        clean_df = preprocessed_df.copy(deep=True).sort_values(by=date_column, kind="mergesort").reset_index(drop=True)
        split_idx = max(1, min(len(clean_df) - 1, int(round(len(clean_df) * train_ratio))))
        train_df = clean_df.iloc[:split_idx].copy()
        test_df = clean_df.iloc[split_idx:].copy()
        cutoff_ts = pd.Timestamp(train_df[date_column].iloc[-1])
        notes.append("Using preprocessed dataset with chronological split.")
    elif active_df is not None:
        prep = run_preprocessing_pipeline(
            raw_df=active_df,
            date_column=date_column,
            target_column=target_column,
            config=PreprocessingConfig(train_ratio=train_ratio),
        )
        clean_df = prep.after_df
        train_df = prep.train_df
        test_df = prep.test_df
        cutoff_ts = prep.split_cutoff_timestamp
        notes.append("Automatically preprocessed a working copy of the uploaded dataset.")
    else:
        raise ValueError("No uploaded dataset is available. Please upload or load a dataset first.")

    if train_df[target_column].isna().any() or test_df[target_column].isna().any():
        raise ValueError(
            f"Target column '{target_column}' contains missing values. "
            "Please apply missing-value imputation on Data Preprocessing before training."
        )

    # Prepare engineered features for ML/DL models
    use_existing_fe = (
        fe_result is not None
        and fe_result.date_column == date_column
        and fe_result.target_column == target_column
    )
    if use_existing_fe:
        X_train = fe_result.X_train.copy()
        y_train = fe_result.y_train.copy()
        X_test = fe_result.X_test.copy()
        y_test = fe_result.y_test.copy()
        ml_train_ts = fe_result.train_timestamps.copy()
        ml_test_ts = fe_result.test_timestamps.copy()
        notes.append(f"Using {len(fe_result.feature_names)} engineered features from Feature Engineering.")
    else:
        extra_cols = get_available_numeric_predictors(
            clean_df,
            date_column=date_column,
            target_column=target_column,
        )
        auto_fe = generate_features(
            preprocessed_df=clean_df,
            date_column=date_column,
            target_column=target_column,
            config=FeatureEngineeringConfig(
                extra_numeric_cols=tuple(extra_cols),
                lag_extra_numeric=True,
                train_ratio=train_ratio,
            ),
            split_cutoff_timestamp=cutoff_ts,
        )
        X_train = auto_fe.X_train
        y_train = auto_fe.y_train
        X_test = auto_fe.X_test
        y_test = auto_fe.y_test
        ml_train_ts = auto_fe.train_timestamps
        ml_test_ts = auto_fe.test_timestamps
        notes.append(
            f"Generated {len(auto_fe.feature_names)} default lag/rolling/calendar features automatically."
        )

    # Drop any residual warm-up NaNs safely if user preserved them in Feature Engineering
    if X_train.isna().any().any():
        valid_tr = X_train.notna().all(axis=1)
        X_train = X_train.loc[valid_tr].reset_index(drop=True)
        y_train = y_train.loc[valid_tr].reset_index(drop=True)
        ml_train_ts = ml_train_ts.loc[valid_tr].reset_index(drop=True)
        notes.append("Filtered initial NaN warm-up rows from X_train for ML/DL compatibility.")

    if X_test.isna().any().any():
        valid_te = X_test.notna().all(axis=1)
        X_test = X_test.loc[valid_te].reset_index(drop=True)
        y_test = y_test.loc[valid_te].reset_index(drop=True)
        ml_test_ts = ml_test_ts.loc[valid_te].reset_index(drop=True)

    if X_train.empty or X_test.empty:
        raise ValueError("Prepared ML training or testing matrix is empty.")

    return PreparedTrainingData(
        date_column=date_column,
        target_column=target_column,
        uni_train_y=train_df[target_column].astype(float).reset_index(drop=True),
        uni_test_y=test_df[target_column].astype(float).reset_index(drop=True),
        uni_train_timestamps=pd.to_datetime(train_df[date_column]).reset_index(drop=True),
        uni_test_timestamps=pd.to_datetime(test_df[date_column]).reset_index(drop=True),
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        ml_train_timestamps=ml_train_ts,
        ml_test_timestamps=ml_test_ts,
        preparation_notes=notes,
    )


def train_single_model(
    model_key: str,
    prepared: PreparedTrainingData,
    hparams: TrainingHyperparameters,
    save_dir: Optional[Path] = None,
) -> ModelTrainingResult:
    """Train one of the six forecasting models using its proper input representation."""
    if model_key == "arima":
        return train_arima_model(
            y_train=prepared.uni_train_y,
            y_test=prepared.uni_test_y,
            train_timestamps=prepared.uni_train_timestamps,
            test_timestamps=prepared.uni_test_timestamps,
            p=hparams.arima_p,
            d=hparams.arima_d,
            q=hparams.arima_q,
            auto_arima=hparams.arima_auto,
            save_dir=save_dir,
        )

    if model_key == "svr":
        return train_svr_model(
            X_train=prepared.X_train,
            y_train=prepared.y_train,
            X_test=prepared.X_test,
            y_test=prepared.y_test,
            train_timestamps=prepared.ml_train_timestamps,
            test_timestamps=prepared.ml_test_timestamps,
            kernel=hparams.svr_kernel,
            C=hparams.svr_c,
            epsilon=hparams.svr_epsilon,
            gamma=hparams.svr_gamma,
            save_dir=save_dir,
        )

    if model_key == "random_forest":
        return train_random_forest_model(
            X_train=prepared.X_train,
            y_train=prepared.y_train,
            X_test=prepared.X_test,
            y_test=prepared.y_test,
            train_timestamps=prepared.ml_train_timestamps,
            test_timestamps=prepared.ml_test_timestamps,
            n_estimators=hparams.rf_n_estimators,
            max_depth=hparams.rf_max_depth,
            min_samples_split=hparams.rf_min_samples_split,
            random_state=hparams.random_state,
            save_dir=save_dir,
        )

    if model_key == "xgboost":
        return train_xgboost_model(
            X_train=prepared.X_train,
            y_train=prepared.y_train,
            X_test=prepared.X_test,
            y_test=prepared.y_test,
            train_timestamps=prepared.ml_train_timestamps,
            test_timestamps=prepared.ml_test_timestamps,
            n_estimators=hparams.xgb_n_estimators,
            learning_rate=hparams.xgb_learning_rate,
            max_depth=hparams.xgb_max_depth,
            subsample=hparams.xgb_subsample,
            random_state=hparams.random_state,
            save_dir=save_dir,
        )

    if model_key == "lstm":
        return train_lstm_model(
            X_train=prepared.X_train,
            y_train=prepared.y_train,
            X_test=prepared.X_test,
            y_test=prepared.y_test,
            train_timestamps=prepared.ml_train_timestamps,
            test_timestamps=prepared.ml_test_timestamps,
            lookback=hparams.rnn_lookback,
            units=hparams.rnn_units,
            dropout=hparams.rnn_dropout,
            epochs=hparams.rnn_epochs,
            batch_size=hparams.rnn_batch_size,
            learning_rate=hparams.rnn_learning_rate,
            random_state=hparams.random_state,
            save_dir=save_dir,
        )

    if model_key == "gru":
        return train_gru_model(
            X_train=prepared.X_train,
            y_train=prepared.y_train,
            X_test=prepared.X_test,
            y_test=prepared.y_test,
            train_timestamps=prepared.ml_train_timestamps,
            test_timestamps=prepared.ml_test_timestamps,
            lookback=hparams.rnn_lookback,
            units=hparams.rnn_units,
            dropout=hparams.rnn_dropout,
            epochs=hparams.rnn_epochs,
            batch_size=hparams.rnn_batch_size,
            learning_rate=hparams.rnn_learning_rate,
            random_state=hparams.random_state,
            save_dir=save_dir,
        )

    raise ValueError(f"Unknown forecasting model key: '{model_key}'")


def predict_with_saved_model(
    artifact_path: Path,
    X_input: Optional[pd.DataFrame] = None,
    steps: Optional[int] = None,
    X_history: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """Reload any saved model artifact and generate predictions using the common interface."""
    bundle = load_joblib_bundle(artifact_path)
    model_key = bundle.get("model_key")

    if model_key == "arima":
        if steps is None or steps < 1:
            raise ValueError("Positive 'steps' must be provided when predicting with a saved ARIMA model.")
        return predict_arima(artifact_path=artifact_path, steps=steps)

    if X_input is None or X_input.empty:
        raise ValueError(f"Feature DataFrame X_input is required to predict with '{model_key}'.")

    if model_key == "svr":
        return predict_svr(artifact_path=artifact_path, X_input=X_input)
    if model_key == "random_forest":
        return predict_random_forest(artifact_path=artifact_path, X_input=X_input)
    if model_key == "xgboost":
        return predict_xgboost(artifact_path=artifact_path, X_input=X_input)
    if model_key == "lstm":
        return predict_lstm(artifact_path=artifact_path, X_input=X_input, X_history=X_history)
    if model_key == "gru":
        return predict_gru(artifact_path=artifact_path, X_input=X_input, X_history=X_history)

    raise ValueError(f"Unsupported saved model key: '{model_key}'")


def list_saved_model_artifacts(models_dir: Path) -> List[Dict[str, Any]]:
    """Inspect saved *_model.joblib artifacts inside the models directory."""
    if not models_dir.is_dir():
        return []

    artifacts: List[Dict[str, Any]] = []
    for path in sorted(models_dir.glob("*_model.joblib")):
        try:
            bundle = load_joblib_bundle(path)
            artifacts.append(
                {
                    "filename": path.name,
                    "path": path,
                    "model_key": bundle.get("model_key", "unknown"),
                    "model_name": bundle.get("model_name", path.stem),
                    "model_family": bundle.get("model_family", "unknown"),
                    "trained_at_utc": bundle.get("trained_at_utc", "N/A"),
                    "params": bundle.get("params", {}),
                    "metrics": bundle.get("metrics"),
                    "feature_names": bundle.get("feature_names", []),
                }
            )
        except Exception:
            continue
    return artifacts
