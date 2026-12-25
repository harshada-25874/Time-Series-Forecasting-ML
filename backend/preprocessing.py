"""
Reusable backend module for time-series data preprocessing.

Design principles:
- Never mutates the original uploaded DataFrame (always operates on a deep copy).
- Fits statistical parameters (mean, median, IQR/Z-score bounds) strictly on the
  chronological training split to prevent future-data leakage.
- Never silently deletes observations; duplicate or missing-row actions are explicit
  and fully counted in the preprocessing summary.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


DUPLICATE_STRATEGIES: tuple[str, ...] = (
    "Keep All (Report Only)",
    "Aggregate Duplicates (Mean for Numeric Columns)",
    "Keep First Occurrence",
    "Keep Last Occurrence",
)

MISSING_VALUE_STRATEGIES: tuple[str, ...] = (
    "Keep As-Is (No Imputation)",
    "Forward Fill (ffill)",
    "Backward Fill (bfill)",
    "Mean Imputation (Fit on Train Split)",
    "Linear Interpolation (Time-Series, Split-Safe)",
)

OUTLIER_DETECTION_METHODS: tuple[str, ...] = (
    "IQR (Interquartile Range)",
    "Z-Score (Standard Deviation)",
)

OUTLIER_HANDLING_STRATEGIES: tuple[str, ...] = (
    "Flag Only (Keep Original Values)",
    "Clip to Train Bounds (Winsorize)",
    "Replace with Train Median",
    "Interpolate Outliers (Split-Safe)",
)


@dataclass(frozen=True)
class FrequencyReport:
    """Summary of timestamp regularity and irregular intervals."""

    inferred_freq: str
    dominant_interval: str
    expected_interval_seconds: Optional[float]
    min_interval: str
    max_interval: str
    irregular_interval_count: int
    irregular_examples: pd.DataFrame


@dataclass(frozen=True)
class PreprocessingConfig:
    """User-selected preprocessing parameters."""

    train_ratio: float = 0.80
    duplicate_strategy: str = "Aggregate Duplicates (Mean for Numeric Columns)"
    missing_strategy: str = "Linear Interpolation (Time-Series, Split-Safe)"
    outlier_method: str = "IQR (Interquartile Range)"
    outlier_threshold: float = 1.5
    outlier_strategy: str = "Flag Only (Keep Original Values)"


@dataclass
class PreprocessingResult:
    """Complete output and audit summary from running the preprocessing pipeline."""

    before_df: pd.DataFrame
    after_df: pd.DataFrame
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    pre_outlier_target: pd.Series
    date_column: str
    target_column: str
    split_cutoff_timestamp: pd.Timestamp
    original_row_count: int
    final_row_count: int
    missing_values_before: int
    missing_values_after: int
    missing_values_handled: int
    target_missing_before: int
    target_missing_after: int
    duplicate_timestamps_detected: int
    duplicate_rows_detected: int
    duplicate_records_handled: int
    outliers_detected: int
    outliers_handled: int
    outlier_mask: pd.Series
    outlier_lower_bound: Optional[float]
    outlier_upper_bound: Optional[float]
    fitted_train_mean: Optional[float]
    fitted_train_median: Optional[float]
    frequency_report: FrequencyReport
    notes: List[str] = field(default_factory=list)


def _format_timedelta(td: Optional[pd.Timedelta]) -> str:
    """Format a Pandas Timedelta into a clean human-readable string."""
    if td is None or pd.isna(td):
        return "N/A"
    total_seconds = td.total_seconds()
    if total_seconds == 0:
        return "0s"
    if abs(total_seconds) < 60:
        return f"{total_seconds:.2f}s"
    if abs(total_seconds) < 3600:
        return f"{total_seconds / 60:.2f} min"
    if abs(total_seconds) < 86400:
        return f"{total_seconds / 3600:.2f} hr"
    return f"{total_seconds / 86400:.2f} day(s)"


def analyze_timestamp_frequency(
    dt_series: pd.Series,
    date_column: str,
) -> FrequencyReport:
    """Inspect sorted timestamps to detect dominant frequency and irregular gaps."""
    clean_dt = pd.Series(dt_series).dropna().sort_values(kind="mergesort")
    if len(clean_dt) < 2:
        return FrequencyReport(
            inferred_freq="Insufficient timestamps",
            dominant_interval="N/A",
            expected_interval_seconds=None,
            min_interval="N/A",
            max_interval="N/A",
            irregular_interval_count=0,
            irregular_examples=pd.DataFrame(
                columns=["Previous Timestamp", "Current Timestamp", "Interval", "Expected Interval"]
            ),
        )

    deltas = clean_dt.diff().dropna()
    positive_deltas = deltas[deltas > pd.Timedelta(0)]

    inferred = "Irregular / Unknown"
    try:
        unique_sorted = pd.DatetimeIndex(clean_dt.drop_duplicates())
        if len(unique_sorted) >= 3:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                guess = pd.infer_freq(unique_sorted)
            if guess is not None:
                inferred = str(getattr(guess, "freqstr", guess))
    except Exception:
        inferred = "Irregular / Unknown"

    if positive_deltas.empty:
        return FrequencyReport(
            inferred_freq=inferred,
            dominant_interval="0s (all timestamps identical)",
            expected_interval_seconds=0.0,
            min_interval="0s",
            max_interval="0s",
            irregular_interval_count=0,
            irregular_examples=pd.DataFrame(
                columns=["Previous Timestamp", "Current Timestamp", "Interval", "Expected Interval"]
            ),
        )

    mode_candidates = positive_deltas.mode()
    dominant_td = mode_candidates.iloc[0] if not mode_candidates.empty else positive_deltas.median()
    expected_sec = float(dominant_td.total_seconds())

    # Allow tiny floating-point tolerance (1 millisecond)
    tolerance = pd.Timedelta(milliseconds=1)
    irregular_mask = (deltas - dominant_td).abs() > tolerance
    irregular_indices = deltas.index[irregular_mask]

    examples_rows = []
    for idx in irregular_indices[:25]:
        pos = clean_dt.index.get_loc(idx)
        # Handle non-unique index positions defensively
        if isinstance(pos, slice):
            pos_int = pos.start
        elif isinstance(pos, (np.ndarray, list)):
            pos_int = int(np.flatnonzero(pos)[0])
        else:
            pos_int = int(pos)

        prev_ts = clean_dt.iloc[pos_int - 1] if pos_int > 0 else pd.NaT
        curr_ts = clean_dt.iloc[pos_int]
        examples_rows.append(
            {
                f"Previous {date_column}": prev_ts,
                f"Current {date_column}": curr_ts,
                "Observed Interval": _format_timedelta(deltas.loc[idx].iloc[0] if isinstance(deltas.loc[idx], pd.Series) else deltas.loc[idx]),
                "Expected Interval": _format_timedelta(dominant_td),
            }
        )

    return FrequencyReport(
        inferred_freq=inferred,
        dominant_interval=_format_timedelta(dominant_td),
        expected_interval_seconds=expected_sec,
        min_interval=_format_timedelta(positive_deltas.min()),
        max_interval=_format_timedelta(positive_deltas.max()),
        irregular_interval_count=int(irregular_mask.sum()),
        irregular_examples=pd.DataFrame(examples_rows),
    )


def _compute_split_index(row_count: int, train_ratio: float) -> int:
    """Compute a chronological train/test split boundary keeping at least 1 row in each split when possible."""
    if row_count <= 1:
        return row_count
    split_idx = int(round(row_count * train_ratio))
    return max(1, min(row_count - 1, split_idx))


def _handle_duplicates(
    df: pd.DataFrame,
    date_column: str,
    strategy: str,
) -> Tuple[pd.DataFrame, int]:
    """Handle duplicate timestamps according to the user's explicit strategy."""
    dup_ts_count = int(df[date_column].duplicated().sum())
    if dup_ts_count == 0 or strategy == "Keep All (Report Only)":
        return df, 0

    if strategy == "Keep First Occurrence":
        deduped = df.drop_duplicates(subset=[date_column], keep="first").reset_index(drop=True)
        return deduped, int(len(df) - len(deduped))

    if strategy == "Keep Last Occurrence":
        deduped = df.drop_duplicates(subset=[date_column], keep="last").reset_index(drop=True)
        return deduped, int(len(df) - len(deduped))

    if strategy == "Aggregate Duplicates (Mean for Numeric Columns)":
        agg_spec: Dict[str, str] = {}
        for col in df.columns:
            if col == date_column:
                continue
            if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
                agg_spec[col] = "mean"
            else:
                agg_spec[col] = "first"

        grouped = (
            df.groupby(date_column, sort=False, as_index=False)
            .agg(agg_spec)
            .sort_values(by=date_column, kind="mergesort")
            .reset_index(drop=True)
        )
        return grouped, int(len(df) - len(grouped))

    raise ValueError(f"Unsupported duplicate handling strategy: {strategy}")


def _impute_series_split_safe(
    train_series: pd.Series,
    test_series: pd.Series,
    strategy: str,
    is_numeric: bool,
) -> Tuple[pd.Series, pd.Series, Optional[float]]:
    """
    Impute missing values without future-data leakage.

    - Mean imputation computes the mean exclusively from train_series.
    - Interpolation runs independently within train_series and test_series so test
      values never influence training rows.
    - Forward fill uses only preceding observations (causal); at the train->test
      boundary it may carry forward the last training value into test, which is causal.
    - Backward fill runs within each split separately so test values do not leak into train.
    """
    tr = train_series.copy()
    te = test_series.copy()
    fitted_mean: Optional[float] = None

    if strategy == "Keep As-Is (No Imputation)":
        return tr, te, fitted_mean

    if strategy == "Forward Fill (ffill)":
        tr = tr.ffill()
        if not tr.dropna().empty and not te.empty and pd.isna(te.iloc[0]):
            # Causal carry-forward from last valid training observation
            te.iloc[0] = tr.dropna().iloc[-1]
        te = te.ffill()
        return tr, te, fitted_mean

    if strategy == "Backward Fill (bfill)":
        # Run within each split separately so test data never leaks back into train
        tr = tr.bfill()
        te = te.bfill()
        return tr, te, fitted_mean

    if strategy == "Mean Imputation (Fit on Train Split)":
        if is_numeric:
            valid_tr = tr.dropna()
            if not valid_tr.empty:
                fitted_mean = float(valid_tr.mean())
                tr = tr.fillna(fitted_mean)
                te = te.fillna(fitted_mean)
        return tr, te, fitted_mean

    if strategy == "Linear Interpolation (Time-Series, Split-Safe)":
        if is_numeric:
            if tr.notna().sum() >= 2:
                tr = tr.interpolate(method="linear", limit_direction="forward")
            tr = tr.ffill()
            if te.notna().sum() >= 2:
                te = te.interpolate(method="linear", limit_direction="forward")
            if not tr.dropna().empty and not te.empty and pd.isna(te.iloc[0]):
                te.iloc[0] = tr.dropna().iloc[-1]
            te = te.ffill()
        return tr, te, fitted_mean

    raise ValueError(f"Unsupported missing-value strategy: {strategy}")


def _detect_outliers_from_train(
    train_target: pd.Series,
    full_target: pd.Series,
    method: str,
    threshold: float,
) -> Tuple[pd.Series, Optional[float], Optional[float], Optional[float]]:
    """
    Fit outlier bounds strictly on train_target and detect outliers across full_target.

    Returns (outlier_mask, lower_bound, upper_bound, train_median).
    """
    valid_train = train_target.dropna()
    if len(valid_train) < 3:
        empty_mask = pd.Series(False, index=full_target.index)
        median_val = float(valid_train.median()) if not valid_train.empty else None
        return empty_mask, None, None, median_val

    train_median = float(valid_train.median())

    if method == "IQR (Interquartile Range)":
        q1 = float(valid_train.quantile(0.25))
        q3 = float(valid_train.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr
    elif method == "Z-Score (Standard Deviation)":
        mean_val = float(valid_train.mean())
        std_val = float(valid_train.std(ddof=0))
        if std_val == 0.0:
            empty_mask = pd.Series(False, index=full_target.index)
            return empty_mask, mean_val, mean_val, train_median
        lower = mean_val - threshold * std_val
        upper = mean_val + threshold * std_val
    else:
        raise ValueError(f"Unsupported outlier detection method: {method}")

    mask = full_target.notna() & ((full_target < lower) | (full_target > upper))
    return mask, float(lower), float(upper), train_median


def run_preprocessing_pipeline(
    raw_df: pd.DataFrame,
    date_column: str,
    target_column: str,
    config: PreprocessingConfig,
) -> PreprocessingResult:
    """
    Execute the complete, leakage-safe time-series preprocessing pipeline on a copy of raw_df.

    Raises:
        ValueError: If columns are missing, dates cannot be parsed, target is non-numeric,
                    or dataset is too small.
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("Cannot preprocess an empty dataset.")
    if date_column not in raw_df.columns:
        raise ValueError(f"Date column '{date_column}' not found in dataset.")
    if target_column not in raw_df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")
    if date_column == target_column:
        raise ValueError("Date column and target column must be different.")
    if not (0.5 <= config.train_ratio <= 0.95):
        raise ValueError("Train ratio must be between 0.50 and 0.95.")

    # Never modify the original uploaded DataFrame
    before_df = raw_df.copy(deep=True)
    working_df = raw_df.copy(deep=True)
    original_row_count = int(len(working_df))
    missing_values_before = int(working_df.isna().sum().sum())
    target_missing_before = int(working_df[target_column].isna().sum())
    duplicate_rows_detected = int(working_df.duplicated().sum())

    notes: List[str] = []

    # 1. Validate & convert date column to datetime
    if pd.api.types.is_bool_dtype(working_df[date_column]) or pd.api.types.is_numeric_dtype(
        working_df[date_column]
    ):
        raise ValueError(
            f"Date column '{date_column}' has numeric/boolean dtype ({working_df[date_column].dtype}) "
            "and cannot be safely converted to timestamps."
        )

    missing_date_rows = int(working_df[date_column].isna().sum())
    if missing_date_rows > 0:
        raise ValueError(
            f"Date column '{date_column}' contains {missing_date_rows} missing timestamp(s). "
            "Observations with missing timestamps are not silently deleted; please fix the source CSV."
        )

    if not pd.api.types.is_datetime64_any_dtype(working_df[date_column]):
        as_str = working_df[date_column].astype(str).str.strip()
        try:
            parsed_dt = pd.to_datetime(as_str, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            parsed_dt = pd.to_datetime(as_str, errors="coerce")
        invalid_dt_count = int(parsed_dt.isna().sum())
        if invalid_dt_count > 0:
            raise ValueError(
                f"Date column '{date_column}' contains {invalid_dt_count} invalid date value(s) "
                "that could not be parsed."
            )
        working_df[date_column] = parsed_dt
        notes.append(f"Converted '{date_column}' to datetime64 format.")

    # 2. Validate & ensure numeric target column
    if pd.api.types.is_bool_dtype(working_df[target_column]) or pd.api.types.is_datetime64_any_dtype(
        working_df[target_column]
    ):
        raise ValueError(
            f"Target column '{target_column}' ({working_df[target_column].dtype}) must be numeric."
        )

    if not pd.api.types.is_numeric_dtype(working_df[target_column]):
        non_null_mask = working_df[target_column].notna()
        coerced = pd.to_numeric(working_df[target_column], errors="coerce")
        failed_numeric = int((non_null_mask & coerced.isna()).sum())
        if failed_numeric > 0:
            raise ValueError(
                f"Target column '{target_column}' contains {failed_numeric} non-numeric value(s)."
            )
        working_df[target_column] = coerced
        notes.append(f"Converted numeric strings in '{target_column}' to float64.")

    if working_df[target_column].dropna().empty:
        raise ValueError(f"Target column '{target_column}' has no non-null numeric values.")

    # 3. Sort chronologically
    was_sorted = bool(working_df[date_column].is_monotonic_increasing)
    working_df = working_df.sort_values(by=date_column, kind="mergesort").reset_index(drop=True)
    if not was_sorted:
        notes.append(f"Sorted dataset chronologically by '{date_column}'.")

    # 4. Detect & handle duplicate timestamps
    duplicate_timestamps_detected = int(working_df[date_column].duplicated().sum())
    working_df, duplicate_records_handled = _handle_duplicates(
        working_df,
        date_column=date_column,
        strategy=config.duplicate_strategy,
    )
    if duplicate_timestamps_detected > 0:
        notes.append(
            f"Detected {duplicate_timestamps_detected} duplicate timestamp(s); "
            f"strategy '{config.duplicate_strategy}' handled {duplicate_records_handled} record(s)."
        )

    # 5. Analyze timestamp frequency & irregular intervals
    freq_report = analyze_timestamp_frequency(working_df[date_column], date_column=date_column)
    if freq_report.irregular_interval_count > 0:
        notes.append(
            f"Detected {freq_report.irregular_interval_count} irregular timestamp interval(s) "
            f"(dominant interval: {freq_report.dominant_interval})."
        )

    # 6. Chronological train/test split boundary for leakage-free fitting
    split_idx = _compute_split_index(len(working_df), config.train_ratio)
    train_df = working_df.iloc[:split_idx].copy()
    test_df = working_df.iloc[split_idx:].copy()
    split_cutoff_timestamp = pd.Timestamp(working_df[date_column].iloc[split_idx - 1])

    # 7. Split-safe missing-value imputation
    fitted_train_mean: Optional[float] = None
    for col in working_df.columns:
        if col == date_column:
            continue
        is_num = pd.api.types.is_numeric_dtype(working_df[col]) and not pd.api.types.is_bool_dtype(
            working_df[col]
        )
        tr_col, te_col, col_mean = _impute_series_split_safe(
            train_df[col],
            test_df[col],
            strategy=config.missing_strategy,
            is_numeric=is_num,
        )
        train_df[col] = tr_col
        test_df[col] = te_col
        if col == target_column and col_mean is not None:
            fitted_train_mean = col_mean

    working_df = pd.concat([train_df, test_df], ignore_index=True)
    missing_values_after = int(working_df.isna().sum().sum())
    target_missing_after = int(working_df[target_column].isna().sum())
    missing_values_handled = max(0, missing_values_before - missing_values_after)

    if config.missing_strategy != "Keep As-Is (No Imputation)":
        notes.append(
            f"Applied '{config.missing_strategy}' cleanly across chronological splits "
            f"(handled {missing_values_handled} missing value(s))."
        )

    # 8. Outlier detection (fitted strictly on training split) & handling
    pre_outlier_target = working_df[target_column].copy()
    outlier_mask, lower_bound, upper_bound, train_median = _detect_outliers_from_train(
        train_target=train_df[target_column],
        full_target=working_df[target_column],
        method=config.outlier_method,
        threshold=config.outlier_threshold,
    )
    outliers_detected = int(outlier_mask.sum())
    outliers_handled = 0

    if outliers_detected > 0 and config.outlier_strategy != "Flag Only (Keep Original Values)":
        if config.outlier_strategy == "Clip to Train Bounds (Winsorize)":
            if lower_bound is not None and upper_bound is not None:
                working_df[target_column] = working_df[target_column].clip(
                    lower=lower_bound,
                    upper=upper_bound,
                )
                outliers_handled = outliers_detected
        elif config.outlier_strategy == "Replace with Train Median":
            if train_median is not None:
                working_df.loc[outlier_mask, target_column] = train_median
                outliers_handled = outliers_detected
        elif config.outlier_strategy == "Interpolate Outliers (Split-Safe)":
            temp_series = working_df[target_column].copy()
            temp_series.loc[outlier_mask] = np.nan
            tr_clean, te_clean, _ = _impute_series_split_safe(
                temp_series.iloc[:split_idx],
                temp_series.iloc[split_idx:],
                strategy="Linear Interpolation (Time-Series, Split-Safe)",
                is_numeric=True,
            )
            working_df[target_column] = pd.concat([tr_clean, te_clean], ignore_index=True)
            outliers_handled = outliers_detected
        else:
            raise ValueError(f"Unsupported outlier handling strategy: {config.outlier_strategy}")

        notes.append(
            f"Detected {outliers_detected} outlier(s) using {config.outlier_method} "
            f"(fitted on train split) and applied '{config.outlier_strategy}'."
        )
    elif outliers_detected > 0:
        notes.append(
            f"Detected {outliers_detected} outlier(s) using {config.outlier_method} "
            "(flagged only; original values preserved)."
        )

    # Refresh train/test splits after outlier handling
    train_df = working_df.iloc[:split_idx].copy()
    test_df = working_df.iloc[split_idx:].copy()

    return PreprocessingResult(
        before_df=before_df,
        after_df=working_df,
        train_df=train_df,
        test_df=test_df,
        pre_outlier_target=pre_outlier_target,
        date_column=date_column,
        target_column=target_column,
        split_cutoff_timestamp=split_cutoff_timestamp,
        original_row_count=original_row_count,
        final_row_count=int(len(working_df)),
        missing_values_before=missing_values_before,
        missing_values_after=missing_values_after,
        missing_values_handled=missing_values_handled,
        target_missing_before=target_missing_before,
        target_missing_after=target_missing_after,
        duplicate_timestamps_detected=duplicate_timestamps_detected,
        duplicate_rows_detected=duplicate_rows_detected,
        duplicate_records_handled=duplicate_records_handled,
        outliers_detected=outliers_detected,
        outliers_handled=outliers_handled,
        outlier_mask=outlier_mask,
        outlier_lower_bound=lower_bound,
        outlier_upper_bound=upper_bound,
        fitted_train_mean=fitted_train_mean,
        fitted_train_median=train_median,
        frequency_report=freq_report,
        notes=notes,
    )
