"""
Reusable backend module for fair chronological Train / Validation / Test evaluation
and comparison across all six forecasting models (ARIMA, SVR, Random Forest,
XGBoost, LSTM, and GRU).

Guarantees:
- Identical held-out chronological test period and target scale across all models.
- Validation split is used strictly for tuning / early stopping (never test data).
- Actual MAE, RMSE, and MAPE computed directly from model predictions.
- Safe MAPE handling for sparse zeros and all-zero / constant target series.
- Per-model failure isolation so failed models are reported clearly without crashing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.feature_engineering import (
    FeatureEngineeringConfig,
    FeatureEngineeringResult,
    generate_features,
    get_available_numeric_predictors,
)
from backend.model_trainer import MODEL_BY_KEY, MODEL_CATALOG, TrainingHyperparameters
from backend.preprocessing import PreprocessingConfig, run_preprocessing_pipeline
from models import (
    ModelTrainingResult,
    compute_forecast_metrics,
    train_arima_model,
    train_gru_model,
    train_lstm_model,
    train_random_forest_model,
    train_svr_model,
    train_xgboost_model,
)

EVALUATION_METRICS: tuple[str, ...] = ("RMSE", "MAE", "MAPE (%)")


@dataclass(frozen=True)
class EvaluationSplitConfig:
    """Chronological 3-way split ratios summing to 1.0."""

    train_ratio: float = 0.70
    val_ratio: float = 0.15

    @property
    def test_ratio(self) -> float:
        return round(1.0 - self.train_ratio - self.val_ratio, 6)


@dataclass
class PreparedEvaluationData:
    """Aligned Train / Validation / Test splits sharing an identical Test period."""

    date_column: str
    target_column: str
    # Univariate slices for statistical models (ARIMA)
    uni_train_y: pd.Series
    uni_val_y: pd.Series
    uni_test_y: pd.Series
    uni_train_timestamps: pd.Series
    uni_val_timestamps: pd.Series
    uni_test_timestamps: pd.Series
    # Tabular / sequence slices for ML & DL models
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    ml_train_timestamps: pd.Series
    ml_val_timestamps: pd.Series
    ml_test_timestamps: pd.Series
    # Common Test ground truth asserted identical across families
    common_test_timestamps: pd.Series
    common_y_test: np.ndarray
    train_cutoff_ts: pd.Timestamp
    val_cutoff_ts: pd.Timestamp
    notes: List[str] = field(default_factory=list)


@dataclass
class ModelEvaluationEntry:
    """Evaluation outcome for a single forecasting algorithm on the shared test period."""

    model_key: str
    model_name: str
    model_family: str
    status: str  # "Evaluated" | "Failed"
    mae: Optional[float]
    rmse: Optional[float]
    mape: Optional[float]
    zero_actual_count: int
    mape_note: str
    training_time_seconds: float
    val_mae: Optional[float] = None
    val_rmse: Optional[float] = None
    test_timestamps: Optional[pd.Series] = None
    y_test: Optional[np.ndarray] = None
    y_pred: Optional[np.ndarray] = None
    params: Dict[str, Any] = field(default_factory=dict)
    artifact_path: Optional[Path] = None
    error_message: str = ""


@dataclass
class ModelComparisonReport:
    """Complete multi-model comparison report on a shared chronological test period."""

    entries: List[ModelEvaluationEntry]
    comparison_df: pd.DataFrame
    selected_metric: str
    best_model_key: Optional[str]
    best_model_name: Optional[str]
    best_metric_value: Optional[float]
    date_column: str
    target_column: str
    train_row_count: int
    val_row_count: int
    test_row_count: int
    common_test_start: pd.Timestamp
    common_test_end: pd.Timestamp
    common_test_timestamps: pd.Series
    common_y_test: np.ndarray
    explanation: str
    notes: List[str] = field(default_factory=list)


def prepare_evaluation_splits(
    active_df: Optional[pd.DataFrame],
    date_column: str,
    target_column: str,
    split_config: EvaluationSplitConfig,
    preprocessed_df: Optional[pd.DataFrame] = None,
    fe_result: Optional[FeatureEngineeringResult] = None,
) -> PreparedEvaluationData:
    """
    Create chronological Train / Validation / Test splits with an identical Test period
    for both univariate statistical models (ARIMA) and ML/DL models.
    """
    if split_config.train_ratio < 0.4 or split_config.val_ratio < 0.05 or split_config.test_ratio < 0.05:
        raise ValueError(
            "Train, Validation, and Test ratios must each be positive (Train >= 40%, Val >= 5%, Test >= 5%)."
        )

    notes: List[str] = []
    if preprocessed_df is not None:
        clean_df = (
            preprocessed_df.copy(deep=True)
            .sort_values(by=date_column, kind="mergesort")
            .reset_index(drop=True)
        )
        notes.append("Using preprocessed dataset from Data Preprocessing.")
    elif active_df is not None:
        prep = run_preprocessing_pipeline(
            raw_df=active_df,
            date_column=date_column,
            target_column=target_column,
            config=PreprocessingConfig(train_ratio=split_config.train_ratio + split_config.val_ratio),
        )
        clean_df = prep.after_df
        notes.append("Automatically preprocessed a clean working copy of the uploaded dataset.")
    else:
        raise ValueError("No dataset loaded. Please upload or load a dataset first.")

    clean_df[date_column] = pd.to_datetime(clean_df[date_column])
    if clean_df[target_column].isna().any():
        raise ValueError(
            f"Target column '{target_column}' contains missing values. "
            "Run Data Preprocessing with missing-value handling before model evaluation."
        )

    # Determine feature engineering configuration (unscaled first so we split Train/Val/Test cleanly)
    extra_cols = get_available_numeric_predictors(
        clean_df,
        date_column=date_column,
        target_column=target_column,
    )
    if fe_result is not None and fe_result.date_column == date_column and fe_result.target_column == target_column:
        # Infer lag/window choices from existing feature names when available
        lags = tuple(
            sorted(int(c.split("_")[1]) for c in fe_result.feature_names if c.startswith("lag_") and c.split("_")[1].isdigit())
        ) or (1, 2, 3, 7)
        windows = tuple(
            sorted(
                {
                    int(c.split("_")[-1])
                    for c in fe_result.feature_names
                    if c.startswith("rolling_") and c.split("_")[-1].isdigit()
                }
            )
        ) or (3, 7)
        fe_cfg = FeatureEngineeringConfig(
            lags=lags,
            rolling_windows=windows,
            extra_numeric_cols=tuple(extra_cols),
            lag_extra_numeric=True,
            scaler_name="None (Raw Features)",
            train_ratio=split_config.train_ratio + split_config.val_ratio,
        )
        notes.append("Aligned feature set with Feature Engineering configuration.")
    else:
        fe_cfg = FeatureEngineeringConfig(
            extra_numeric_cols=tuple(extra_cols),
            lag_extra_numeric=True,
            scaler_name="None (Raw Features)",
            train_ratio=split_config.train_ratio + split_config.val_ratio,
        )
        notes.append("Generated default lag, shifted-rolling, and calendar features.")

    fe_all = generate_features(
        preprocessed_df=clean_df,
        date_column=date_column,
        target_column=target_column,
        config=fe_cfg,
    )

    n_ml = len(fe_all.feature_table)
    if n_ml < 20:
        raise ValueError(
            f"At least 20 post-warmup observations are required for 3-way Train/Val/Test evaluation (found {n_ml})."
        )

    idx_train = max(10, int(round(n_ml * split_config.train_ratio)))
    idx_val = max(idx_train + 2, int(round(n_ml * (split_config.train_ratio + split_config.val_ratio))))
    if idx_val >= n_ml:
        idx_val = n_ml - 2
        idx_train = min(idx_train, idx_val - 2)

    X_full = fe_all.X_full
    y_full = fe_all.y_full
    ts_full = fe_all.timestamps

    X_train = X_full.iloc[:idx_train].reset_index(drop=True)
    y_train = y_full.iloc[:idx_train].reset_index(drop=True)
    ml_train_ts = ts_full.iloc[:idx_train].reset_index(drop=True)

    X_val = X_full.iloc[idx_train:idx_val].reset_index(drop=True)
    y_val = y_full.iloc[idx_train:idx_val].reset_index(drop=True)
    ml_val_ts = ts_full.iloc[idx_train:idx_val].reset_index(drop=True)

    X_test = X_full.iloc[idx_val:].reset_index(drop=True)
    y_test = y_full.iloc[idx_val:].reset_index(drop=True)
    ml_test_ts = ts_full.iloc[idx_val:].reset_index(drop=True)

    train_cutoff_ts = pd.Timestamp(ml_train_ts.iloc[-1])
    val_cutoff_ts = pd.Timestamp(ml_val_ts.iloc[-1])

    # Align univariate ARIMA splits to exact same chronological cutoff timestamps
    uni_dt = clean_df[date_column]
    uni_train_mask = uni_dt <= train_cutoff_ts
    uni_val_mask = (uni_dt > train_cutoff_ts) & (uni_dt <= val_cutoff_ts)
    uni_test_mask = uni_dt > val_cutoff_ts

    uni_train_y = clean_df.loc[uni_train_mask, target_column].astype(float).reset_index(drop=True)
    uni_val_y = clean_df.loc[uni_val_mask, target_column].astype(float).reset_index(drop=True)
    uni_test_y = clean_df.loc[uni_test_mask, target_column].astype(float).reset_index(drop=True)

    uni_train_ts = clean_df.loc[uni_train_mask, date_column].reset_index(drop=True)
    uni_val_ts = clean_df.loc[uni_val_mask, date_column].reset_index(drop=True)
    uni_test_ts = clean_df.loc[uni_test_mask, date_column].reset_index(drop=True)

    # Guarantee identical test period & ground truth across univariate and ML/DL families
    if len(uni_test_y) != len(y_test) or not np.allclose(uni_test_y.to_numpy(), y_test.to_numpy()):
        raise ValueError(
            "Could not align an identical test period across statistical and ML models "
            "(possibly due to duplicate timestamps). Please aggregate/deduplicate timestamps in Data Preprocessing."
        )

    notes.append(
        f"Chronological 3-way split aligned on identical test period: "
        f"Train={len(X_train):,} | Val={len(X_val):,} | Test={len(X_test):,} "
        f"({ml_test_ts.iloc[0]} to {ml_test_ts.iloc[-1]})."
    )

    return PreparedEvaluationData(
        date_column=date_column,
        target_column=target_column,
        uni_train_y=uni_train_y,
        uni_val_y=uni_val_y,
        uni_test_y=uni_test_y,
        uni_train_timestamps=uni_train_ts,
        uni_val_timestamps=uni_val_ts,
        uni_test_timestamps=uni_test_ts,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        ml_train_timestamps=ml_train_ts,
        ml_val_timestamps=ml_val_ts,
        ml_test_timestamps=ml_test_ts,
        common_test_timestamps=ml_test_ts,
        common_y_test=y_test.to_numpy(dtype=float),
        train_cutoff_ts=train_cutoff_ts,
        val_cutoff_ts=val_cutoff_ts,
        notes=notes,
    )


def _format_mape_note(mape_val: Optional[float], zero_count: int, total_count: int) -> str:
    """Create a clear note explaining MAPE behavior when zero actual values exist."""
    if mape_val is None:
        return "Undefined (all test actuals are 0)"
    if zero_count > 0:
        return f"Excluded {zero_count}/{total_count} zero actual(s)"
    return "Computed on all test actuals"


def _evaluate_single_model(
    model_key: str,
    splits: PreparedEvaluationData,
    hparams: TrainingHyperparameters,
    save_dir: Optional[Path] = None,
) -> ModelEvaluationEntry:
    """Train and evaluate a single forecasting algorithm strictly on Train/Val -> Test."""
    spec = MODEL_BY_KEY[model_key]
    start_t = time.perf_counter()

    try:
        val_mae: Optional[float] = None
        val_rmse: Optional[float] = None

        if model_key == "arima":
            res: ModelTrainingResult = train_arima_model(
                y_train=splits.uni_train_y,
                y_test=splits.uni_test_y,
                train_timestamps=splits.uni_train_timestamps,
                test_timestamps=splits.uni_test_timestamps,
                p=hparams.arima_p,
                d=hparams.arima_d,
                q=hparams.arima_q,
                auto_arima=hparams.arima_auto,
                y_val=splits.uni_val_y,
                save_dir=save_dir,
            )
        elif model_key == "svr":
            # Evaluate on Val first for validation audit, then evaluate on shared Test
            val_res = train_svr_model(
                X_train=splits.X_train,
                y_train=splits.y_train,
                X_test=splits.X_val,
                y_test=splits.y_val,
                train_timestamps=splits.ml_train_timestamps,
                test_timestamps=splits.ml_val_timestamps,
                kernel=hparams.svr_kernel,
                C=hparams.svr_c,
                epsilon=hparams.svr_epsilon,
                gamma=hparams.svr_gamma,
                save_dir=None,
            )
            val_mae, val_rmse = val_res.metrics["MAE"], val_res.metrics["RMSE"]
            res = train_svr_model(
                X_train=splits.X_train,
                y_train=splits.y_train,
                X_test=splits.X_test,
                y_test=splits.y_test,
                train_timestamps=splits.ml_train_timestamps,
                test_timestamps=splits.ml_test_timestamps,
                kernel=hparams.svr_kernel,
                C=hparams.svr_c,
                epsilon=hparams.svr_epsilon,
                gamma=hparams.svr_gamma,
                save_dir=save_dir,
            )
        elif model_key == "random_forest":
            val_res = train_random_forest_model(
                X_train=splits.X_train,
                y_train=splits.y_train,
                X_test=splits.X_val,
                y_test=splits.y_val,
                train_timestamps=splits.ml_train_timestamps,
                test_timestamps=splits.ml_val_timestamps,
                n_estimators=hparams.rf_n_estimators,
                max_depth=hparams.rf_max_depth,
                min_samples_split=hparams.rf_min_samples_split,
                random_state=hparams.random_state,
                save_dir=None,
            )
            val_mae, val_rmse = val_res.metrics["MAE"], val_res.metrics["RMSE"]
            res = train_random_forest_model(
                X_train=splits.X_train,
                y_train=splits.y_train,
                X_test=splits.X_test,
                y_test=splits.y_test,
                train_timestamps=splits.ml_train_timestamps,
                test_timestamps=splits.ml_test_timestamps,
                n_estimators=hparams.rf_n_estimators,
                max_depth=hparams.rf_max_depth,
                min_samples_split=hparams.rf_min_samples_split,
                random_state=hparams.random_state,
                save_dir=save_dir,
            )
        elif model_key == "xgboost":
            val_res = train_xgboost_model(
                X_train=splits.X_train,
                y_train=splits.y_train,
                X_test=splits.X_val,
                y_test=splits.y_val,
                train_timestamps=splits.ml_train_timestamps,
                test_timestamps=splits.ml_val_timestamps,
                n_estimators=hparams.xgb_n_estimators,
                learning_rate=hparams.xgb_learning_rate,
                max_depth=hparams.xgb_max_depth,
                subsample=hparams.xgb_subsample,
                random_state=hparams.random_state,
                save_dir=None,
            )
            val_mae, val_rmse = val_res.metrics["MAE"], val_res.metrics["RMSE"]
            res = train_xgboost_model(
                X_train=splits.X_train,
                y_train=splits.y_train,
                X_test=splits.X_test,
                y_test=splits.y_test,
                train_timestamps=splits.ml_train_timestamps,
                test_timestamps=splits.ml_test_timestamps,
                n_estimators=hparams.xgb_n_estimators,
                learning_rate=hparams.xgb_learning_rate,
                max_depth=hparams.xgb_max_depth,
                subsample=hparams.xgb_subsample,
                random_state=hparams.random_state,
                save_dir=save_dir,
            )
        elif model_key == "lstm":
            res = train_lstm_model(
                X_train=splits.X_train,
                y_train=splits.y_train,
                X_test=splits.X_test,
                y_test=splits.y_test,
                train_timestamps=splits.ml_train_timestamps,
                test_timestamps=splits.ml_test_timestamps,
                lookback=hparams.rnn_lookback,
                units=hparams.rnn_units,
                dropout=hparams.rnn_dropout,
                epochs=hparams.rnn_epochs,
                batch_size=hparams.rnn_batch_size,
                learning_rate=hparams.rnn_learning_rate,
                random_state=hparams.random_state,
                X_val=splits.X_val,
                y_val=splits.y_val,
                save_dir=save_dir,
            )
        elif model_key == "gru":
            res = train_gru_model(
                X_train=splits.X_train,
                y_train=splits.y_train,
                X_test=splits.X_test,
                y_test=splits.y_test,
                train_timestamps=splits.ml_train_timestamps,
                test_timestamps=splits.ml_test_timestamps,
                lookback=hparams.rnn_lookback,
                units=hparams.rnn_units,
                dropout=hparams.rnn_dropout,
                epochs=hparams.rnn_epochs,
                batch_size=hparams.rnn_batch_size,
                learning_rate=hparams.rnn_learning_rate,
                random_state=hparams.random_state,
                X_val=splits.X_val,
                y_val=splits.y_val,
                save_dir=save_dir,
            )
        else:
            raise ValueError(f"Unsupported model key: {model_key}")

        # Verify alignment & scale against common_y_test
        if len(res.y_pred) != len(splits.common_y_test):
            raise ValueError(
                f"Prediction length mismatch for {spec.display_name}: "
                f"expected {len(splits.common_y_test)}, got {len(res.y_pred)}."
            )

        metrics = compute_forecast_metrics(splits.common_y_test, res.y_pred)
        zero_cnt = int(metrics.get("zero_actual_count", 0.0) or 0)
        mape_val = metrics["MAPE (%)"]

        return ModelEvaluationEntry(
            model_key=spec.key,
            model_name=res.model_name,
            model_family=spec.family,
            status="Evaluated",
            mae=metrics["MAE"],
            rmse=metrics["RMSE"],
            mape=mape_val,
            zero_actual_count=zero_cnt,
            mape_note=_format_mape_note(mape_val, zero_cnt, len(splits.common_y_test)),
            training_time_seconds=res.training_time_seconds,
            val_mae=val_mae,
            val_rmse=val_rmse,
            test_timestamps=splits.common_test_timestamps,
            y_test=splits.common_y_test,
            y_pred=res.y_pred,
            params=res.params,
            artifact_path=res.artifact_path,
        )
    except Exception as exc:
        return ModelEvaluationEntry(
            model_key=spec.key,
            model_name=spec.display_name,
            model_family=spec.family,
            status="Failed",
            mae=None,
            rmse=None,
            mape=None,
            zero_actual_count=0,
            mape_note="Evaluation failed",
            training_time_seconds=time.perf_counter() - start_t,
            error_message=str(exc),
        )


def _metric_value_for_entry(entry: ModelEvaluationEntry, metric: str) -> Optional[float]:
    """Return numeric value of the selected evaluation metric for sorting."""
    if entry.status != "Evaluated":
        return None
    if metric == "MAE":
        return entry.mae
    if metric == "RMSE":
        return entry.rmse
    if metric == "MAPE (%)":
        return entry.mape
    return entry.rmse


def build_comparison_dataframe(
    entries: List[ModelEvaluationEntry],
    selected_metric: str,
) -> pd.DataFrame:
    """Build a sorted comparison table with Model name, MAE, RMSE, MAPE, and Training time."""
    sorted_entries = sorted(
        entries,
        key=lambda e: (
            0 if _metric_value_for_entry(e, selected_metric) is not None else 1,
            _metric_value_for_entry(e, selected_metric)
            if _metric_value_for_entry(e, selected_metric) is not None
            else float("inf"),
            e.rmse if e.rmse is not None else float("inf"),
        ),
    )

    rows = []
    for idx, entry in enumerate(sorted_entries, start=1):
        rank_val = idx if _metric_value_for_entry(entry, selected_metric) is not None else None
        rows.append(
            {
                "Rank": rank_val,
                "Model Name": entry.model_name,
                "MAE": round(entry.mae, 4) if entry.mae is not None else None,
                "RMSE": round(entry.rmse, 4) if entry.rmse is not None else None,
                "MAPE (%)": round(entry.mape, 2) if entry.mape is not None else None,
                "Training Time (s)": round(entry.training_time_seconds, 3),
                "Status": entry.status,
                "Notes": entry.error_message if entry.status == "Failed" else entry.mape_note,
            }
        )
    return pd.DataFrame(rows)


def _build_comparison_explanation(
    entries: List[ModelEvaluationEntry],
    selected_metric: str,
    best_entry: Optional[ModelEvaluationEntry],
    runner_up: Optional[ModelEvaluationEntry],
    test_count: int,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> str:
    """Generate a concise, factual explanation strictly from computed evaluation results."""
    evaluated = [e for e in entries if e.status == "Evaluated"]
    failed = [e for e in entries if e.status == "Failed"]

    if not evaluated:
        return (
            "None of the selected models completed evaluation successfully. "
            "Review the error messages in the comparison table above."
        )

    parts: List[str] = []
    if best_entry is not None:
        best_val = _metric_value_for_entry(best_entry, selected_metric)
        if best_val is not None:
            unit = "%" if selected_metric == "MAPE (%)" else ""
            parts.append(
                f"Across **{len(evaluated)} evaluated model(s)** on the shared **{test_count}-step** test period "
                f"(`{start_ts}` to `{end_ts}`), **{best_entry.model_name}** achieved the lowest "
                f"**{selected_metric}** at **{best_val:,.4f}{unit}** "
                f"(MAE={best_entry.mae:,.4f}, RMSE={best_entry.rmse:,.4f}, "
                f"training time={best_entry.training_time_seconds:.2f}s)."
            )
            if runner_up is not None:
                runner_val = _metric_value_for_entry(runner_up, selected_metric)
                if runner_val is not None:
                    diff = runner_val - best_val
                    parts.append(
                        f"**{runner_up.model_name}** ranked second with {selected_metric} of "
                        f"**{runner_val:,.4f}{unit}** (+{diff:,.4f}{unit} higher error)."
                    )
        else:
            parts.append(
                f"**{selected_metric}** could not be computed because all actual test values are zero; "
                "compare models using **MAE** or **RMSE** instead."
            )

    zero_notes = [e for e in evaluated if e.zero_actual_count > 0]
    if zero_notes:
        cnt = zero_notes[0].zero_actual_count
        if zero_notes[0].mape is None:
            parts.append("All actual test targets equal 0, so MAPE is reported as undefined (`None`).")
        else:
            parts.append(f"Excluded **{cnt}** zero-valued actual observation(s) when calculating MAPE.")

    if failed:
        failed_names = ", ".join(e.model_name for e in failed)
        parts.append(f"Model(s) that failed to train/evaluate: **{failed_names}**.")

    return " ".join(parts)


def rank_comparison_report(
    report: ModelComparisonReport,
    selected_metric: str,
) -> ModelComparisonReport:
    """Re-rank an existing ModelComparisonReport by a newly chosen evaluation metric."""
    if selected_metric not in EVALUATION_METRICS:
        selected_metric = "RMSE"

    comp_df = build_comparison_dataframe(report.entries, selected_metric)
    valid_ranked = [
        e for e in report.entries if _metric_value_for_entry(e, selected_metric) is not None
    ]
    valid_ranked.sort(key=lambda e: float(_metric_value_for_entry(e, selected_metric)))  # type: ignore[arg-type]

    best_entry = valid_ranked[0] if valid_ranked else None
    runner_up = valid_ranked[1] if len(valid_ranked) > 1 else None

    explanation = _build_comparison_explanation(
        entries=report.entries,
        selected_metric=selected_metric,
        best_entry=best_entry,
        runner_up=runner_up,
        test_count=report.test_row_count,
        start_ts=report.common_test_start,
        end_ts=report.common_test_end,
    )

    return ModelComparisonReport(
        entries=report.entries,
        comparison_df=comp_df,
        selected_metric=selected_metric,
        best_model_key=best_entry.model_key if best_entry else None,
        best_model_name=best_entry.model_name if best_entry else None,
        best_metric_value=_metric_value_for_entry(best_entry, selected_metric) if best_entry else None,
        date_column=report.date_column,
        target_column=report.target_column,
        train_row_count=report.train_row_count,
        val_row_count=report.val_row_count,
        test_row_count=report.test_row_count,
        common_test_start=report.common_test_start,
        common_test_end=report.common_test_end,
        common_test_timestamps=report.common_test_timestamps,
        common_y_test=report.common_y_test,
        explanation=explanation,
        notes=report.notes,
    )


def evaluate_all_models(
    splits: PreparedEvaluationData,
    hparams: TrainingHyperparameters,
    model_keys: Optional[List[str]] = None,
    selected_metric: str = "RMSE",
    save_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> ModelComparisonReport:
    """Evaluate all requested forecasting models on the exact same chronological test period."""
    keys_to_run = model_keys or [spec.key for spec in MODEL_CATALOG]
    entries: List[ModelEvaluationEntry] = []

    total = len(keys_to_run)
    for idx, key in enumerate(keys_to_run):
        if progress_callback is not None:
            progress_callback(idx, total, MODEL_BY_KEY[key].display_name)
        entry = _evaluate_single_model(
            model_key=key,
            splits=splits,
            hparams=hparams,
            save_dir=save_dir,
        )
        entries.append(entry)

    if progress_callback is not None:
        progress_callback(total, total, "Complete")

    base_report = ModelComparisonReport(
        entries=entries,
        comparison_df=pd.DataFrame(),
        selected_metric=selected_metric,
        best_model_key=None,
        best_model_name=None,
        best_metric_value=None,
        date_column=splits.date_column,
        target_column=splits.target_column,
        train_row_count=len(splits.X_train),
        val_row_count=len(splits.X_val),
        test_row_count=len(splits.X_test),
        common_test_start=pd.Timestamp(splits.common_test_timestamps.iloc[0]),
        common_test_end=pd.Timestamp(splits.common_test_timestamps.iloc[-1]),
        common_test_timestamps=splits.common_test_timestamps,
        common_y_test=splits.common_y_test,
        explanation="",
        notes=splits.notes,
    )
    return rank_comparison_report(base_report, selected_metric=selected_metric)
