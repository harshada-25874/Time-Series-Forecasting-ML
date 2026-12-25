"""
Reusable backend module for leakage-free time-series feature engineering.

Design principles:
- Never mutates the preprocessed DataFrame (always operates on a deep copy).
- Computes lag and rolling statistics strictly from past target observations
  (rolling statistics use shift(1) so current/future target values never leak into X).
- Maintains chronological ordering across feature extraction and train/test splitting.
- Fits feature scalers strictly on X_train before transforming X_test.
- Provides reusable tabular (X, y) and sequence-window preparation helpers for different model families.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

DEFAULT_LAG_OPTIONS: tuple[int, ...] = (1, 2, 3, 7, 14, 30)
DEFAULT_ROLLING_WINDOWS: tuple[int, ...] = (3, 7, 14, 30)
ROLLING_STAT_OPTIONS: tuple[str, ...] = ("Mean", "Std", "Min", "Max")
DATE_FEATURE_OPTIONS: tuple[str, ...] = (
    "Year",
    "Month",
    "Day",
    "Day of week",
    "Quarter",
    "Hour",
    "Is weekend",
)
SCALER_OPTIONS: tuple[str, ...] = (
    "None (Raw Features)",
    "StandardScaler (Train-Fitted)",
    "MinMaxScaler (Train-Fitted)",
    "RobustScaler (Train-Fitted)",
)
MISSING_ROW_STRATEGIES: tuple[str, ...] = (
    "Drop Initial Warm-up Rows (Recommended for ML)",
    "Keep All Rows (Preserve Warm-up NaNs)",
)


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    """User-selected feature engineering parameters."""

    lags: Tuple[int, ...] = (1, 2, 3, 7)
    rolling_windows: Tuple[int, ...] = (3, 7)
    rolling_stats: Tuple[str, ...] = ("Mean", "Std", "Min", "Max")
    date_features: Tuple[str, ...] = ("Year", "Month", "Day", "Day of week", "Quarter")
    extra_numeric_cols: Tuple[str, ...] = ()
    lag_extra_numeric: bool = True
    missing_row_strategy: str = "Drop Initial Warm-up Rows (Recommended for ML)"
    scaler_name: str = "None (Raw Features)"
    train_ratio: float = 0.80


@dataclass
class FeatureEngineeringResult:
    """Complete engineered feature dataset, ML matrices (X, y), and audit metadata."""

    feature_table: pd.DataFrame
    timestamps: pd.Series
    date_column: str
    target_column: str
    feature_names: List[str]
    X_full: pd.DataFrame
    y_full: pd.Series
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    train_timestamps: pd.Series
    test_timestamps: pd.Series
    split_cutoff_timestamp: pd.Timestamp
    rows_before_warmup_drop: int
    warmup_rows_removed: int
    rows_after: int
    scaler_name: str
    fitted_scaler: Optional[object]
    feature_target_correlations: pd.Series
    model_readiness_notes: Dict[str, str] = field(default_factory=dict)


def get_available_numeric_predictors(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
) -> List[str]:
    """Return non-boolean numeric columns other than date and target columns."""
    return [
        str(col)
        for col in df.columns
        if str(col) not in (date_column, target_column)
        and pd.api.types.is_numeric_dtype(df[col])
        and not pd.api.types.is_bool_dtype(df[col])
    ]


def _build_scaler(scaler_name: str) -> Optional[object]:
    """Instantiate an unfitted scikit-learn scaler for the requested option."""
    if scaler_name == "None (Raw Features)":
        return None
    if scaler_name == "StandardScaler (Train-Fitted)":
        return StandardScaler()
    if scaler_name == "MinMaxScaler (Train-Fitted)":
        return MinMaxScaler()
    if scaler_name == "RobustScaler (Train-Fitted)":
        return RobustScaler()
    raise ValueError(f"Unsupported scaler option: {scaler_name}")


def _extract_date_features(
    dt_series: pd.Series,
    selected_date_features: Tuple[str, ...],
) -> pd.DataFrame:
    """Extract requested calendar features from a datetime64 series."""
    dt = pd.to_datetime(dt_series)
    out = pd.DataFrame(index=dt_series.index)
    extractors = {
        "Year": lambda s: s.dt.year.astype(int),
        "Month": lambda s: s.dt.month.astype(int),
        "Day": lambda s: s.dt.day.astype(int),
        "Day of week": lambda s: s.dt.day_of_week.astype(int),
        "Quarter": lambda s: s.dt.quarter.astype(int),
        "Hour": lambda s: s.dt.hour.astype(int),
        "Is weekend": lambda s: (s.dt.day_of_week >= 5).astype(int),
    }
    for feat_name in selected_date_features:
        if feat_name in extractors:
            col_key = f"date_{feat_name.lower().replace(' ', '_')}"
            out[col_key] = extractors[feat_name](dt)
    return out


def create_sequence_windows(
    X_data: np.ndarray,
    y_data: np.ndarray,
    lookback: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build chronological 3D sliding-window sequences (samples, lookback, features) for LSTM/GRU models.

    Uses strictly past feature steps [i - lookback : i] to predict y_data[i].
    """
    if lookback < 1:
        raise ValueError("Lookback window must be at least 1.")
    if len(X_data) <= lookback:
        raise ValueError(
            f"Need more than {lookback} rows to build sequence windows (found {len(X_data)})."
        )

    seq_x, seq_y = [], []
    for idx in range(lookback, len(X_data)):
        seq_x.append(X_data[idx - lookback : idx])
        seq_y.append(y_data[idx])
    return np.asarray(seq_x), np.asarray(seq_y)


def generate_features(
    preprocessed_df: pd.DataFrame,
    date_column: str,
    target_column: str,
    config: FeatureEngineeringConfig,
    split_cutoff_timestamp: Optional[pd.Timestamp] = None,
) -> FeatureEngineeringResult:
    """
    Generate lag, shifted rolling, calendar, and numerical features without data leakage.

    Raises:
        ValueError: If dataset is invalid, no features are configured, or insufficient rows remain.
    """
    if preprocessed_df is None or preprocessed_df.empty:
        raise ValueError("Preprocessed dataset is empty.")
    if date_column not in preprocessed_df.columns:
        raise ValueError(f"Date column '{date_column}' not found.")
    if target_column not in preprocessed_df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")

    clean_lags = sorted({int(lag) for lag in config.lags if int(lag) >= 1})
    clean_windows = sorted({int(w) for w in config.rolling_windows if int(w) >= 2})
    clean_stats = [s for s in config.rolling_stats if s in ROLLING_STAT_OPTIONS]

    if (
        not clean_lags
        and not (clean_windows and clean_stats)
        and not config.date_features
        and not config.extra_numeric_cols
    ):
        raise ValueError(
            "Please select at least one lag, rolling statistic, date feature, or numeric variable."
        )

    # Work strictly on a chronologically sorted deep copy
    working = preprocessed_df.copy(deep=True)
    working[date_column] = pd.to_datetime(working[date_column])
    working = working.sort_values(by=date_column, kind="mergesort").reset_index(drop=True)

    target_series = pd.to_numeric(working[target_column], errors="raise").astype(float)
    if target_series.isna().any():
        raise ValueError(
            f"Target column '{target_column}' still contains {int(target_series.isna().sum())} missing value(s). "
            "Please apply missing-value imputation in Data Preprocessing first."
        )

    feature_frames: List[pd.DataFrame] = []

    # 1. Lag features (strictly past target observations t - k)
    if clean_lags:
        lag_df = pd.DataFrame(index=working.index)
        for lag in clean_lags:
            lag_df[f"lag_{lag}"] = target_series.shift(lag)
        feature_frames.append(lag_df)

    # 2. Rolling statistical features (computed on shift(1) to prevent target leakage)
    if clean_windows and clean_stats:
        shifted_target = target_series.shift(1)
        roll_df = pd.DataFrame(index=working.index)
        for window in clean_windows:
            roller = shifted_target.rolling(window=window, min_periods=window)
            if "Mean" in clean_stats:
                roll_df[f"rolling_mean_{window}"] = roller.mean()
            if "Std" in clean_stats:
                roll_df[f"rolling_std_{window}"] = roller.std()
            if "Min" in clean_stats:
                roll_df[f"rolling_min_{window}"] = roller.min()
            if "Max" in clean_stats:
                roll_df[f"rolling_max_{window}"] = roller.max()
        feature_frames.append(roll_df)

    # 3. Date-based features
    if config.date_features:
        date_df = _extract_date_features(working[date_column], config.date_features)
        if not date_df.empty:
            feature_frames.append(date_df)

    # 4. Additional numerical predictors
    if config.extra_numeric_cols:
        extra_df = pd.DataFrame(index=working.index)
        for col in config.extra_numeric_cols:
            if col in working.columns and col not in (date_column, target_column):
                col_series = pd.to_numeric(working[col], errors="coerce").astype(float)
                if config.lag_extra_numeric:
                    extra_df[f"{col}_lag_1"] = col_series.shift(1)
                else:
                    extra_df[str(col)] = col_series
        if not extra_df.empty:
            feature_frames.append(extra_df)

    X_raw = pd.concat(feature_frames, axis=1)
    feature_names = list(X_raw.columns)
    if not feature_names:
        raise ValueError("No valid features were generated from the selected options.")

    combined = pd.concat(
        [
            working[[date_column]].rename(columns={date_column: date_column}),
            target_series.rename(target_column),
            X_raw,
        ],
        axis=1,
    )

    rows_before = int(len(combined))

    # Handle missing rows created by lag and rolling warm-up
    if config.missing_row_strategy == "Drop Initial Warm-up Rows (Recommended for ML)":
        valid_mask = X_raw.notna().all(axis=1)
        combined = combined.loc[valid_mask].reset_index(drop=True)
    elif config.missing_row_strategy == "Keep All Rows (Preserve Warm-up NaNs)":
        pass
    else:
        raise ValueError(f"Unsupported missing row strategy: {config.missing_row_strategy}")

    rows_after = int(len(combined))
    warmup_rows_removed = rows_before - rows_after

    if rows_after < 4:
        raise ValueError(
            f"Only {rows_after} valid row(s) remain after lag/rolling warm-up. "
            "Reduce maximum lag/window sizes or use a larger dataset."
        )

    timestamps = combined[date_column].reset_index(drop=True)
    y_full = combined[target_column].astype(float).reset_index(drop=True)
    X_full = combined[feature_names].reset_index(drop=True)

    # Determine chronological train/test split preserving preprocessing cutoff when available
    if split_cutoff_timestamp is not None:
        train_mask = timestamps <= pd.Timestamp(split_cutoff_timestamp)
        train_count = int(train_mask.sum())
        if train_count < 2 or (rows_after - train_count) < 1:
            split_idx = max(1, min(rows_after - 1, int(round(rows_after * config.train_ratio))))
        else:
            split_idx = train_count
    else:
        split_idx = max(1, min(rows_after - 1, int(round(rows_after * config.train_ratio))))

    X_train_raw = X_full.iloc[:split_idx].copy()
    X_test_raw = X_full.iloc[split_idx:].copy()
    y_train = y_full.iloc[:split_idx].copy()
    y_test = y_full.iloc[split_idx:].copy()
    train_timestamps = timestamps.iloc[:split_idx].copy()
    test_timestamps = timestamps.iloc[split_idx:].copy()
    effective_cutoff = pd.Timestamp(train_timestamps.iloc[-1])

    # Fit scaler strictly on X_train to prevent data leakage
    fitted_scaler = _build_scaler(config.scaler_name)
    if fitted_scaler is not None:
        if X_train_raw.isna().any().any() or X_test_raw.isna().any().any():
            raise ValueError(
                "Cannot fit or apply feature scaling while NaN warm-up rows are present. "
                "Select 'Drop Initial Warm-up Rows (Recommended for ML)' before scaling."
            )
        X_train = pd.DataFrame(
            fitted_scaler.fit_transform(X_train_raw),
            columns=feature_names,
            index=X_train_raw.index,
        )
        X_test = pd.DataFrame(
            fitted_scaler.transform(X_test_raw),
            columns=feature_names,
            index=X_test_raw.index,
        )
        X_full_out = pd.concat([X_train, X_test], ignore_index=True)
    else:
        X_train = X_train_raw
        X_test = X_test_raw
        X_full_out = X_full

    # Feature-target correlation computed strictly on training split (non-NaN rows)
    train_corr_df = X_train.assign(_target_=y_train).dropna()
    if len(train_corr_df) >= 3:
        corrs = train_corr_df.corr(method="pearson")["_target_"].drop(labels=["_target_"])
        feature_target_corrs = corrs.fillna(0.0).sort_values(key=lambda s: s.abs(), ascending=False)
    else:
        feature_target_corrs = pd.Series(0.0, index=feature_names)

    feature_table = pd.concat(
        [timestamps.rename(date_column), y_full.rename(target_column), X_full_out],
        axis=1,
    )

    model_notes = {
        "Tree / Linear ML (XGBoost, Random Forest, Ridge)": (
            f"Ready with 2D matrix X_train {X_train.shape} and X_test {X_test.shape}."
        ),
        "Statistical Models (ARIMA / SARIMA / ETS)": (
            f"Uses chronological univariate target y_train ({len(y_train):,} steps) and y_test ({len(y_test):,} steps)."
        ),
        "Deep Learning (LSTM / GRU)": (
            "Use scaled X_train/X_test with create_sequence_windows(X, y, lookback) to form 3D tensors."
        ),
    }

    return FeatureEngineeringResult(
        feature_table=feature_table,
        timestamps=timestamps,
        date_column=date_column,
        target_column=target_column,
        feature_names=feature_names,
        X_full=X_full_out,
        y_full=y_full,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        train_timestamps=train_timestamps,
        test_timestamps=test_timestamps,
        split_cutoff_timestamp=effective_cutoff,
        rows_before_warmup_drop=rows_before,
        warmup_rows_removed=warmup_rows_removed,
        rows_after=rows_after,
        scaler_name=config.scaler_name,
        fitted_scaler=fitted_scaler,
        feature_target_correlations=feature_target_corrs,
        model_readiness_notes=model_notes,
    )
