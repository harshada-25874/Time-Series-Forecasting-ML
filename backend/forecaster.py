"""
Reusable backend module for multi-horizon future time-series forecasting.

Supports all six trained model architectures:
- ARIMA (Statsmodels state extension via append(refit=False) + native 95% intervals)
- SVR, Random Forest, XGBoost (strictly recursive lag/rolling/calendar forecasting)
- LSTM, GRU (autoregressive 3D sliding-window sequence forecasting)

Design principles:
- Never uses actual future test values as future inputs beyond the end of historical data.
- Never generates random predictions; relies strictly on saved/trained model artifacts.
- Validates horizons, frequencies, feature alignment, and missing artifacts cleanly.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.feature_engineering import FeatureEngineeringResult
from backend.model_trainer import MODEL_BY_KEY, list_saved_model_artifacts
from models.base import ModelTrainingResult, load_joblib_bundle

FREQUENCY_CHOICES: tuple[str, ...] = (
    "Auto-Detected",
    "Hourly",
    "Daily",
    "Weekly",
    "Monthly",
    "Quarterly",
)


@dataclass(frozen=True)
class TrainedModelCandidate:
    """Metadata for a trained model available for future forecasting."""

    model_key: str
    model_name: str
    model_family: str
    artifact_path: Optional[Path]
    metrics: Optional[Dict[str, Optional[float]]]
    feature_names: List[str]
    params: Dict[str, Any]
    source_label: str


@dataclass
class FutureForecastResult:
    """Complete future forecast output, historical context, metrics, and audit notes."""

    model_key: str
    model_name: str
    model_family: str
    date_column: str
    target_column: str
    horizon: int
    detected_frequency: str
    used_frequency: str
    historical_timestamps: pd.Series
    historical_values: np.ndarray
    future_timestamps: pd.Series
    forecast_values: np.ndarray
    lower_bounds: Optional[np.ndarray]
    upper_bounds: Optional[np.ndarray]
    interval_label: str
    forecast_df: pd.DataFrame
    held_out_metrics: Optional[Dict[str, Optional[float]]]
    notes: List[str] = field(default_factory=list)


def detect_forecast_frequency(dt_series: pd.Series) -> Tuple[str, pd.Timedelta]:
    """Detect dominant timestamp cadence from sorted historical observations."""
    clean_dt = pd.to_datetime(dt_series).dropna().sort_values(kind="mergesort")
    if len(clean_dt) < 2:
        return "Daily", pd.Timedelta(days=1)

    deltas = clean_dt.diff().dropna()
    positive_deltas = deltas[deltas > pd.Timedelta(0)]
    if positive_deltas.empty:
        return "Daily", pd.Timedelta(days=1)

    median_td = positive_deltas.median()
    median_sec = float(median_td.total_seconds())

    if median_sec < 2700:
        mins = max(1, int(round(median_sec / 60)))
        return f"Sub-hourly ({mins} min)", pd.Timedelta(minutes=mins)
    if 2700 <= median_sec <= 5400:
        return "Hourly", pd.Timedelta(hours=1)
    if 75600 <= median_sec <= 97200:
        return "Daily", pd.Timedelta(days=1)
    if 518400 <= median_sec <= 691200:
        return "Weekly", pd.Timedelta(weeks=1)
    if 2332800 <= median_sec <= 2764800:
        return "Monthly", pd.Timedelta(days=30)
    if 7516800 <= median_sec <= 8208000:
        return "Quarterly", pd.Timedelta(days=91)

    days = max(1, int(round(median_sec / 86400)))
    return f"Custom ({days} day step)", pd.Timedelta(days=days)


def get_recommended_horizons(frequency_label: str) -> List[int]:
    """Suggest sensible horizon step presets appropriate for the dataset frequency."""
    if "Hourly" in frequency_label or "Sub-hourly" in frequency_label:
        return [12, 24, 48, 72, 168]
    if "Daily" in frequency_label:
        return [7, 14, 30, 60, 90]
    if "Weekly" in frequency_label:
        return [4, 8, 12, 26, 52]
    if "Monthly" in frequency_label:
        return [3, 6, 12, 18, 24]
    if "Quarterly" in frequency_label:
        return [2, 4, 8, 12]
    return [7, 14, 30]


def generate_future_timestamps(
    last_timestamp: pd.Timestamp,
    horizon: int,
    frequency_choice: str,
    dt_series: Optional[pd.Series] = None,
) -> Tuple[pd.Series, str, str]:
    """
    Generate strictly future timestamps starting one step after last_timestamp.

    Returns (future_timestamps_series, detected_frequency_label, used_frequency_label).
    """
    if not isinstance(horizon, (int, np.integer)) or int(horizon) < 1 or int(horizon) > 365:
        raise ValueError("Forecast horizon must be a whole number between 1 and 365 steps.")

    horizon_int = int(horizon)
    detected_label, detected_td = (
        detect_forecast_frequency(dt_series) if dt_series is not None else ("Daily", pd.Timedelta(days=1))
    )

    resolved_choice = detected_label if frequency_choice == "Auto-Detected" else frequency_choice
    last_ts = pd.Timestamp(last_timestamp)

    if resolved_choice == "Hourly":
        offset = pd.DateOffset(hours=1)
    elif resolved_choice == "Daily":
        offset = pd.DateOffset(days=1)
    elif resolved_choice == "Weekly":
        offset = pd.DateOffset(weeks=1)
    elif resolved_choice == "Monthly":
        offset = pd.DateOffset(months=1)
    elif resolved_choice == "Quarterly":
        offset = pd.DateOffset(months=3)
    else:
        offset = detected_td

    timestamps = [last_ts + offset * step for step in range(1, horizon_int + 1)]
    return pd.Series(pd.to_datetime(timestamps)), detected_label, resolved_choice


def collect_available_trained_models(
    models_dir: Path,
    trained_models: Optional[Dict[str, ModelTrainingResult]] = None,
    comparison_report: Optional[Any] = None,
) -> List[TrainedModelCandidate]:
    """Aggregate trained models from session state and saved disk artifacts."""
    by_key: Dict[str, TrainedModelCandidate] = {}

    # 1. Disk artifacts first (baseline)
    for item in list_saved_model_artifacts(models_dir):
        key = str(item["model_key"])
        by_key[key] = TrainedModelCandidate(
            model_key=key,
            model_name=str(item["model_name"]),
            model_family=str(item["model_family"]),
            artifact_path=Path(item["path"]),
            metrics=item.get("metrics"),
            feature_names=list(item.get("feature_names") or []),
            params=dict(item.get("params") or {}),
            source_label="Saved Artifact",
        )

    # 2. Enrich with Model Comparison entries (if evaluated in current session)
    if comparison_report is not None and getattr(comparison_report, "entries", None):
        for entry in comparison_report.entries:
            if getattr(entry, "status", None) != "Evaluated":
                continue
            existing = by_key.get(entry.model_key)
            artifact_path = entry.artifact_path or (existing.artifact_path if existing else None)
            feature_names = existing.feature_names if existing else []
            by_key[entry.model_key] = TrainedModelCandidate(
                model_key=entry.model_key,
                model_name=entry.model_name,
                model_family=entry.model_family,
                artifact_path=artifact_path,
                metrics={
                    "MAE": entry.mae,
                    "RMSE": entry.rmse,
                    "MAPE (%)": entry.mape,
                },
                feature_names=feature_names,
                params=dict(entry.params or {}),
                source_label="Model Comparison",
            )

    # 3. Enrich with Model Training results (most recent explicit training in session)
    if trained_models:
        for key, res in trained_models.items():
            existing = by_key.get(key)
            artifact_path = res.artifact_path or (existing.artifact_path if existing else None)
            by_key[key] = TrainedModelCandidate(
                model_key=key,
                model_name=res.model_name,
                model_family=res.model_family,
                artifact_path=artifact_path,
                metrics=dict(res.metrics),
                feature_names=list(res.feature_names or (existing.feature_names if existing else [])),
                params=dict(res.params or {}),
                source_label="Model Training",
            )

    # Order cleanly according to MODEL_CATALOG
    ordered: List[TrainedModelCandidate] = []
    for key in MODEL_BY_KEY:
        if key in by_key:
            ordered.append(by_key[key])
    for key, cand in by_key.items():
        if key not in MODEL_BY_KEY:
            ordered.append(cand)
    return ordered


def _compute_feature_row_for_timestamp(
    feature_names: List[str],
    target_history: List[float],
    ts: pd.Timestamp,
    last_exog_values: Dict[str, float],
) -> pd.DataFrame:
    """Construct a single-row feature DataFrame matching feature_names strictly from past history."""
    row: Dict[str, float] = {}
    n_hist = len(target_history)

    for fname in feature_names:
        if fname.startswith("lag_"):
            lag = int(fname.split("_")[1])
            if n_hist < lag:
                raise ValueError(
                    f"Insufficient historical observations ({n_hist}) for lag feature '{fname}'."
                )
            row[fname] = float(target_history[-lag])
        elif fname.startswith("rolling_mean_"):
            w = int(fname.split("_")[-1])
            if n_hist < w:
                raise ValueError(f"Insufficient history ({n_hist}) for '{fname}'.")
            row[fname] = float(np.mean(target_history[-w:]))
        elif fname.startswith("rolling_std_"):
            w = int(fname.split("_")[-1])
            if n_hist < w:
                raise ValueError(f"Insufficient history ({n_hist}) for '{fname}'.")
            row[fname] = float(np.std(target_history[-w:], ddof=1)) if w > 1 else 0.0
        elif fname.startswith("rolling_min_"):
            w = int(fname.split("_")[-1])
            if n_hist < w:
                raise ValueError(f"Insufficient history ({n_hist}) for '{fname}'.")
            row[fname] = float(np.min(target_history[-w:]))
        elif fname.startswith("rolling_max_"):
            w = int(fname.split("_")[-1])
            if n_hist < w:
                raise ValueError(f"Insufficient history ({n_hist}) for '{fname}'.")
            row[fname] = float(np.max(target_history[-w:]))
        elif fname == "date_year":
            row[fname] = float(ts.year)
        elif fname == "date_month":
            row[fname] = float(ts.month)
        elif fname == "date_day":
            row[fname] = float(ts.day)
        elif fname == "date_day_of_week":
            row[fname] = float(ts.day_of_week)
        elif fname == "date_quarter":
            row[fname] = float(ts.quarter)
        elif fname == "date_hour":
            row[fname] = float(ts.hour)
        elif fname == "date_is_weekend":
            row[fname] = float(1 if ts.day_of_week >= 5 else 0)
        elif fname in last_exog_values:
            row[fname] = float(last_exog_values[fname])
        else:
            raise ValueError(
                f"Cannot construct future feature '{fname}' without historical reference values."
            )

    return pd.DataFrame([row], columns=feature_names)


def _extract_last_exog_values(
    clean_df: pd.DataFrame,
    feature_names: List[str],
    date_column: str,
    target_column: str,
) -> Tuple[Dict[str, float], List[str]]:
    """Capture last observed values for any exogenous numeric predictors in feature_names."""
    exog_map: Dict[str, float] = {}
    used_cols: List[str] = []

    for fname in feature_names:
        if fname.startswith(("lag_", "rolling_", "date_")):
            continue
        base_col = fname[:-6] if fname.endswith("_lag_1") else fname
        if base_col in clean_df.columns and base_col not in (date_column, target_column):
            valid = pd.to_numeric(clean_df[base_col], errors="coerce").dropna()
            if not valid.empty:
                exog_map[fname] = float(valid.iloc[-1])
                used_cols.append(fname)
    return exog_map, used_cols


def _forecast_arima_future(
    artifact_path: Path,
    clean_df: pd.DataFrame,
    target_column: str,
    horizon: int,
    include_intervals: bool,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], str, List[str]]:
    """Extend fitted ARIMA state to the end of clean_df and forecast horizon future steps."""
    bundle = load_joblib_bundle(artifact_path)
    fitted_model = bundle["fitted_model"]
    y_hist = pd.to_numeric(clean_df[target_column], errors="raise").astype(float).to_numpy()
    notes: List[str] = []

    if np.std(y_hist) < 1e-10:
        const_val = float(y_hist[-1])
        preds = np.full(horizon, const_val, dtype=float)
        lower = np.full(horizon, const_val, dtype=float) if include_intervals else None
        upper = np.full(horizon, const_val, dtype=float) if include_intervals else None
        notes.append("Constant historical series: ARIMA projected constant level forward.")
        return preds, lower, upper, "95% Confidence Interval", notes

    n_fitted = len(fitted_model.data.endog)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if len(y_hist) > n_fitted:
            try:
                extended = fitted_model.append(y_hist[n_fitted:], refit=False)
                notes.append(
                    f"Conditioned trained ARIMA state on {len(y_hist) - n_fitted} additional "
                    "historical observation(s) up to the forecast origin without refitting parameters."
                )
            except Exception:
                extended = fitted_model
                notes.append("Generated forecasts directly from trained ARIMA state.")
        else:
            extended = fitted_model
            notes.append("Generated forecasts directly from trained ARIMA state.")

        forecast_obj = extended.get_forecast(steps=horizon)
        preds = np.asarray(forecast_obj.predicted_mean, dtype=float).ravel()

        lower, upper = None, None
        if include_intervals:
            ci = np.asarray(forecast_obj.conf_int(alpha=0.05), dtype=float)
            lower = ci[:, 0]
            upper = ci[:, 1]

    return preds, lower, upper, "95% Confidence Interval (ARIMA)", notes


def _forecast_tabular_recursive(
    artifact_path: Path,
    clean_df: pd.DataFrame,
    date_column: str,
    target_column: str,
    future_timestamps: pd.Series,
    outer_scaler: Optional[object],
) -> Tuple[np.ndarray, List[str]]:
    """Run step-by-step recursive forecasting for SVR, Random Forest, and XGBoost."""
    bundle = load_joblib_bundle(artifact_path)
    estimator = bundle["estimator"]
    feature_names: List[str] = list(bundle.get("feature_names") or [])
    if not feature_names:
        raise ValueError("Saved ML model artifact does not contain feature_names.")

    target_history = list(pd.to_numeric(clean_df[target_column], errors="raise").astype(float).to_numpy())
    last_exog, exog_cols = _extract_last_exog_values(
        clean_df,
        feature_names=feature_names,
        date_column=date_column,
        target_column=target_column,
    )

    preds: List[float] = []
    for ts in future_timestamps:
        row_df = _compute_feature_row_for_timestamp(
            feature_names=feature_names,
            target_history=target_history,
            ts=pd.Timestamp(ts),
            last_exog_values=last_exog,
        )
        if outer_scaler is not None:
            row_df = pd.DataFrame(
                outer_scaler.transform(row_df),
                columns=feature_names,
            )
        y_hat = float(estimator.predict(row_df)[0])
        preds.append(y_hat)
        target_history.append(y_hat)

    notes = [
        f"Executed recursive multi-step forecasting across {len(future_timestamps)} step(s), "
        "feeding each predicted target back into lag and rolling window features."
    ]
    if exog_cols:
        notes.append(
            f"Held exogenous numeric feature(s) ({', '.join(exog_cols)}) constant at their last observed historical values."
        )
    return np.asarray(preds, dtype=float), notes


def _forecast_rnn_sequence(
    artifact_path: Path,
    clean_df: pd.DataFrame,
    date_column: str,
    target_column: str,
    future_timestamps: pd.Series,
    outer_scaler: Optional[object],
) -> Tuple[np.ndarray, List[str]]:
    """Run autoregressive 3D sequence-window forecasting for saved LSTM and GRU models."""
    import tensorflow as tf

    bundle = load_joblib_bundle(artifact_path)
    keras_path = Path(bundle["keras_model_path"])
    if not keras_path.is_file():
        raise FileNotFoundError(f"Saved Keras network file not found: {keras_path}")

    network = tf.keras.models.load_model(keras_path)
    x_scaler = bundle["x_scaler"]
    y_scaler = bundle["y_scaler"]
    lookback = int(bundle["lookback"])
    feature_names: List[str] = list(bundle.get("feature_names") or [])
    if not feature_names:
        raise ValueError("Saved RNN artifact does not contain feature_names.")

    target_all = list(pd.to_numeric(clean_df[target_column], errors="raise").astype(float).to_numpy())
    dt_all = pd.to_datetime(clean_df[date_column]).reset_index(drop=True)
    last_exog, exog_cols = _extract_last_exog_values(
        clean_df,
        feature_names=feature_names,
        date_column=date_column,
        target_column=target_column,
    )

    # Determine minimum historical prefix needed so trailing (lookback - 1) rows have valid lags/rolling
    max_lag = max(
        [int(f.split("_")[1]) for f in feature_names if f.startswith("lag_")] + [0]
    )
    max_win = max(
        [int(f.split("_")[-1]) for f in feature_names if f.startswith("rolling_")] + [0]
    )
    warmup = max(max_lag, max_win)

    if len(clean_df) < warmup + max(1, lookback - 1):
        raise ValueError(
            f"Historical dataset ({len(clean_df)} rows) is too short to build a lookback={lookback} "
            f"sequence context after {warmup} warm-up step(s)."
        )

    # Build trailing (lookback - 1) historical feature rows using strictly observed past values
    scaled_buffer: List[np.ndarray] = []
    if lookback > 1:
        start_idx = len(clean_df) - (lookback - 1)
        for row_idx in range(start_idx, len(clean_df)):
            prefix_exog: Dict[str, float] = {}
            for fname in exog_cols:
                base_col = fname[:-6] if fname.endswith("_lag_1") else fname
                src_idx = max(0, row_idx - 1) if fname.endswith("_lag_1") else row_idx
                prefix_exog[fname] = float(pd.to_numeric(clean_df[base_col].iloc[src_idx], errors="coerce"))

            hist_row = _compute_feature_row_for_timestamp(
                feature_names=feature_names,
                target_history=target_all[:row_idx],
                ts=pd.Timestamp(dt_all.iloc[row_idx]),
                last_exog_values=prefix_exog,
            )
            if outer_scaler is not None:
                hist_row = pd.DataFrame(outer_scaler.transform(hist_row), columns=feature_names)
            scaled_buffer.append(x_scaler.transform(hist_row.to_numpy(dtype=float))[0])

    # Recursively step through each future timestamp
    history_target = list(target_all)
    preds: List[float] = []

    for ts in future_timestamps:
        step_row = _compute_feature_row_for_timestamp(
            feature_names=feature_names,
            target_history=history_target,
            ts=pd.Timestamp(ts),
            last_exog_values=last_exog,
        )
        if outer_scaler is not None:
            step_row = pd.DataFrame(outer_scaler.transform(step_row), columns=feature_names)
        step_scaled = x_scaler.transform(step_row.to_numpy(dtype=float))[0]
        scaled_buffer.append(step_scaled)

        seq_window = np.asarray([scaled_buffer[-lookback:]], dtype=np.float32)
        pred_scaled = network.predict(seq_window, verbose=0).reshape(-1, 1)
        y_hat = float(y_scaler.inverse_transform(pred_scaled)[0, 0])

        preds.append(y_hat)
        history_target.append(y_hat)

    notes = [
        f"Executed autoregressive 3D sequence forecasting (lookback={lookback}, features={len(feature_names)}) "
        f"across {len(future_timestamps)} future step(s)."
    ]
    if exog_cols:
        notes.append(
            f"Held exogenous numeric feature(s) ({', '.join(exog_cols)}) constant at their last observed historical values."
        )
    return np.asarray(preds, dtype=float), notes


def generate_future_forecast(
    candidate: TrainedModelCandidate,
    historical_df: pd.DataFrame,
    date_column: str,
    target_column: str,
    horizon: int,
    frequency_choice: str = "Auto-Detected",
    include_intervals: bool = True,
    fe_result: Optional[FeatureEngineeringResult] = None,
) -> FutureForecastResult:
    """
    Generate future predictions for any trained model (ARIMA, SVR, RF, XGBoost, LSTM, GRU).
    """
    if historical_df is None or historical_df.empty:
        raise ValueError("Historical dataset is empty. Please load and preprocess a dataset first.")
    if candidate.artifact_path is None or not Path(candidate.artifact_path).is_file():
        raise FileNotFoundError(
            f"No saved model artifact found for '{candidate.model_name}'. "
            "Please train the model with saving enabled first."
        )

    clean_df = historical_df.copy(deep=True)
    clean_df[date_column] = pd.to_datetime(clean_df[date_column])
    clean_df = clean_df.sort_values(by=date_column, kind="mergesort").reset_index(drop=True)

    if clean_df[target_column].isna().any():
        raise ValueError(
            f"Target column '{target_column}' contains missing values. "
            "Run Data Preprocessing before generating future forecasts."
        )

    last_ts = pd.Timestamp(clean_df[date_column].iloc[-1])
    future_ts, detected_freq, used_freq = generate_future_timestamps(
        last_timestamp=last_ts,
        horizon=horizon,
        frequency_choice=frequency_choice,
        dt_series=clean_df[date_column],
    )

    outer_scaler = None
    if (
        fe_result is not None
        and fe_result.fitted_scaler is not None
        and candidate.feature_names
        and list(fe_result.feature_names) == list(candidate.feature_names)
    ):
        outer_scaler = fe_result.fitted_scaler

    lower_bounds: Optional[np.ndarray] = None
    upper_bounds: Optional[np.ndarray] = None
    interval_label = "None"

    if candidate.model_key == "arima":
        preds, lower_bounds, upper_bounds, interval_label, notes = _forecast_arima_future(
            artifact_path=Path(candidate.artifact_path),
            clean_df=clean_df,
            target_column=target_column,
            horizon=int(horizon),
            include_intervals=include_intervals,
        )
    elif candidate.model_key in ("svr", "random_forest", "xgboost"):
        preds, notes = _forecast_tabular_recursive(
            artifact_path=Path(candidate.artifact_path),
            clean_df=clean_df,
            date_column=date_column,
            target_column=target_column,
            future_timestamps=future_ts,
            outer_scaler=outer_scaler,
        )
    elif candidate.model_key in ("lstm", "gru"):
        preds, notes = _forecast_rnn_sequence(
            artifact_path=Path(candidate.artifact_path),
            clean_df=clean_df,
            date_column=date_column,
            target_column=target_column,
            future_timestamps=future_ts,
            outer_scaler=outer_scaler,
        )
    else:
        raise ValueError(f"Unsupported model key for future forecasting: '{candidate.model_key}'")

    # Empirical residual uncertainty bands for ML/DL when requested & held-out RMSE exists
    if (
        include_intervals
        and candidate.model_key != "arima"
        and candidate.metrics
        and candidate.metrics.get("RMSE") is not None
    ):
        rmse_val = float(candidate.metrics["RMSE"])
        margin = 1.96 * rmse_val
        lower_bounds = preds - margin
        upper_bounds = preds + margin
        interval_label = "Empirical Band (±1.96 × Held-Out Test RMSE)"

    table_data: Dict[str, Any] = {
        "Step": list(range(1, len(future_ts) + 1)),
        date_column: future_ts,
        f"Forecasted {target_column}": np.round(preds, 4),
    }
    if lower_bounds is not None and upper_bounds is not None:
        table_data["Lower Bound"] = np.round(lower_bounds, 4)
        table_data["Upper Bound"] = np.round(upper_bounds, 4)

    forecast_df = pd.DataFrame(table_data)
    notes.append(
        "Important: Forecasts are model-based estimates derived from historical patterns and "
        "do not guarantee future outcomes."
    )

    return FutureForecastResult(
        model_key=candidate.model_key,
        model_name=candidate.model_name,
        model_family=candidate.model_family,
        date_column=date_column,
        target_column=target_column,
        horizon=int(horizon),
        detected_frequency=detected_freq,
        used_frequency=used_freq,
        historical_timestamps=clean_df[date_column],
        historical_values=clean_df[target_column].astype(float).to_numpy(),
        future_timestamps=future_ts,
        forecast_values=preds,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        interval_label=interval_label,
        forecast_df=forecast_df,
        held_out_metrics=candidate.metrics,
        notes=notes,
    )
