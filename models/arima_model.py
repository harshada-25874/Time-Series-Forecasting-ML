"""
ARIMA forecasting model using Statsmodels (with optional Auto ARIMA selection).

ARIMA operates strictly on the chronological univariate target series y_train and
never forces tabular ML lag/calendar feature matrices into the statistical model.
"""

from __future__ import annotations

import importlib.util
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from models.base import (
    ModelTrainingResult,
    compute_forecast_metrics,
    load_joblib_bundle,
    save_joblib_bundle,
    utc_timestamp_str,
)

MODEL_KEY = "arima"
MODEL_NAME = "ARIMA"
MODEL_FAMILY = "statistical"


def is_pmdarima_available() -> bool:
    """Return True if pmdarima is installed in the active environment."""
    return importlib.util.find_spec("pmdarima") is not None


def _select_arima_order(
    y_train: np.ndarray,
    auto_select: bool,
    manual_order: Tuple[int, int, int],
    y_val: Optional[np.ndarray] = None,
) -> Tuple[Tuple[int, int, int], str]:
    """Select ARIMA (p, d, q) strictly on training/validation data (never test data)."""
    if np.std(y_train) < 1e-10:
        return (0, 0, 0), "Constant target series detected -> ARIMA(0, 0, 0)"

    if not auto_select:
        return manual_order, "Manual (p, d, q) configuration"

    if is_pmdarima_available():
        import pmdarima as pm  # type: ignore[import-not-found]

        auto_model = pm.auto_arima(
            y_train,
            seasonal=False,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
            max_p=3,
            max_d=2,
            max_q=3,
        )
        return tuple(int(v) for v in auto_model.order), "Auto ARIMA via pmdarima on y_train"

    best_score = float("inf")
    best_order = manual_order
    candidates = [
        (p, d, q)
        for p in (0, 1, 2)
        for d in (0, 1)
        for q in (0, 1, 2)
        if not (p == 0 and d == 0 and q == 0)
    ]
    use_val = y_val is not None and len(y_val) >= 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order in candidates:
            try:
                fitted = ARIMA(y_train, order=order).fit()
                if use_val:
                    val_pred = np.asarray(fitted.forecast(steps=len(y_val)), dtype=float).ravel()
                    score = float(np.sqrt(np.mean((y_val - val_pred) ** 2)))
                else:
                    score = float(fitted.aic)
                if np.isfinite(score) and score < best_score:
                    best_score = score
                    best_order = order
            except Exception:
                continue

    metric_label = "Validation RMSE" if use_val else "AIC"
    return best_order, f"Grid search on y_train ({metric_label}={best_score:.2f})"


def train_arima_model(
    y_train: pd.Series,
    y_test: pd.Series,
    train_timestamps: pd.Series,
    test_timestamps: pd.Series,
    p: int = 1,
    d: int = 1,
    q: int = 1,
    auto_arima: bool = True,
    y_val: Optional[pd.Series] = None,
    save_dir: Optional[Path] = None,
) -> ModelTrainingResult:
    """Train a Statsmodels ARIMA model on train (+ optional validation after order selection) and forecast test."""
    y_tr = np.asarray(y_train, dtype=float).ravel()
    y_te = np.asarray(y_test, dtype=float).ravel()
    y_va = np.asarray(y_val, dtype=float).ravel() if y_val is not None and len(y_val) > 0 else None

    if len(y_tr) < 10:
        raise ValueError(f"ARIMA requires at least 10 training observations (found {len(y_tr)}).")
    if len(y_te) < 1:
        raise ValueError("ARIMA requires at least 1 test observation to evaluate.")

    start_time = time.perf_counter()
    selected_order, selection_note = _select_arima_order(
        y_train=y_tr,
        auto_select=auto_arima,
        manual_order=(int(p), int(d), int(q)),
        y_val=y_va,
    )

    # Fit final ARIMA model up to end of validation period (never touching y_test)
    fit_series = np.concatenate([y_tr, y_va]) if y_va is not None else y_tr

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if np.std(fit_series) < 1e-10:
            const_val = float(fit_series[0])
            fitted_model = ARIMA(fit_series, order=(0, 0, 0)).fit()
            y_pred = np.full(len(y_te), const_val, dtype=float)
            selected_order = (0, 0, 0)
        else:
            fitted_model = ARIMA(fit_series, order=selected_order).fit()
            y_pred = np.asarray(fitted_model.forecast(steps=len(y_te)), dtype=float).ravel()

    elapsed = time.perf_counter() - start_time

    metrics = compute_forecast_metrics(y_te, y_pred)
    params: Dict[str, Any] = {
        "order": selected_order,
        "p": selected_order[0],
        "d": selected_order[1],
        "q": selected_order[2],
        "auto_arima": bool(auto_arima),
        "aic": float(fitted_model.aic) if np.isfinite(fitted_model.aic) else None,
        "bic": float(fitted_model.bic) if np.isfinite(fitted_model.bic) else None,
    }

    artifact_path: Optional[Path] = None
    if save_dir is not None:
        artifact_path = save_dir / f"{MODEL_KEY}_model.joblib"
        save_joblib_bundle(
            {
                "model_key": MODEL_KEY,
                "model_name": MODEL_NAME,
                "model_family": MODEL_FAMILY,
                "fitted_model": fitted_model,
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
        feature_names=[],
        notes=[
            "Trained strictly on chronological univariate y_train (no ML lag features forced).",
            f"Order selection: {selection_note} -> ARIMA{selected_order}.",
        ],
    )


def predict_arima(artifact_path: Path, steps: int) -> np.ndarray:
    """Reload a saved ARIMA model bundle and generate multi-step forecasts."""
    if steps < 1:
        raise ValueError("Forecast steps must be at least 1.")
    bundle = load_joblib_bundle(artifact_path)
    fitted_model = bundle["fitted_model"]
    return np.asarray(fitted_model.forecast(steps=int(steps)), dtype=float).ravel()
