"""
Reusable backend module for CSV dataset loading, inspection, and validation.

All inspection and validation operations work on read-only views or temporary copies
so the original uploaded dataset is never mutated.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Tuple, Union

import pandas as pd


@dataclass(frozen=True)
class SampleDatasetInfo:
    """Metadata describing a built-in sample dataset."""

    key: str
    display_name: str
    filename: str
    description: str
    default_date_col: str
    default_target_col: str


SAMPLE_DATASETS: tuple[SampleDatasetInfo, ...] = (
    SampleDatasetInfo(
        key="daily_sales",
        display_name="Daily Sales Forecasting",
        filename="daily_sales_forecasting.csv",
        description="Daily retail store sales (units sold, revenue, and promotions) over 2 years.",
        default_date_col="sale_date",
        default_target_col="daily_revenue",
    ),
    SampleDatasetInfo(
        key="electricity",
        display_name="Electricity Consumption Forecasting",
        filename="electricity_consumption_forecasting.csv",
        description="Hourly electricity demand (kWh), peak demand, and ambient temperature over 60 days.",
        default_date_col="timestamp",
        default_target_col="consumption_kwh",
    ),
    SampleDatasetInfo(
        key="weather",
        display_name="Weather Forecasting",
        filename="weather_forecasting.csv",
        description="Daily weather observations including temperature, humidity, wind speed, and rainfall.",
        default_date_col="observation_date",
        default_target_col="avg_temp_c",
    ),
)

_DATE_NAME_HINT = re.compile(r"(date|time|timestamp|datetime|period|day|month|year)", re.IGNORECASE)


@dataclass(frozen=True)
class DatasetLoadResult:
    """Structured result returned after successfully loading a CSV dataset."""

    dataframe: pd.DataFrame
    filename: str
    size_bytes: int
    row_count: int
    column_count: int
    column_names: List[str]
    dtypes: Dict[str, str]
    memory_usage_bytes: int


@dataclass
class DatasetValidationReport:
    """Detailed validation report for a dataset and selected date/target columns."""

    is_valid: bool
    date_column: str
    target_column: str
    date_valid: bool
    date_parse_success_rate: float
    invalid_date_count: int
    target_valid: bool
    non_numeric_target_count: int
    missing_values_total: int
    missing_by_column: Dict[str, int] = field(default_factory=dict)
    duplicate_rows_count: int = 0
    duplicate_timestamp_count: int = 0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def format_file_size(size_bytes: int) -> str:
    """Format a byte count as a human-readable file size string."""
    if size_bytes < 0:
        return "0 B"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.2f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def list_sample_datasets(datasets_dir: Path) -> List[SampleDatasetInfo]:
    """Return built-in sample datasets that exist inside the datasets directory."""
    if not datasets_dir.is_dir():
        return []
    return [
        sample
        for sample in SAMPLE_DATASETS
        if (datasets_dir / sample.filename).is_file()
    ]


def _extract_raw_bytes(
    source: Union[Path, BinaryIO, bytes],
    filename: Optional[str],
) -> Tuple[bytes, str]:
    """Read raw bytes and resolve filename from a Path, file-like object, or bytes."""
    if isinstance(source, Path):
        if not source.is_file():
            raise FileNotFoundError(f"Dataset file not found: {source}")
        resolved_name = filename or source.name
        return source.read_bytes(), resolved_name

    if isinstance(source, bytes):
        return source, filename or "uploaded_dataset.csv"

    resolved_name = filename or getattr(source, "name", "uploaded_dataset.csv")
    if hasattr(source, "getvalue"):
        raw = source.getvalue()
    else:
        if hasattr(source, "seek"):
            source.seek(0)
        raw = source.read()
    return raw, resolved_name


def _decode_and_read_csv(raw_bytes: bytes) -> pd.DataFrame:
    """Parse CSV bytes into a DataFrame using common encodings with clear errors."""
    last_decode_error: Optional[Exception] = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text_stream = io.StringIO(raw_bytes.decode(encoding))
            return pd.read_csv(text_stream)
        except UnicodeDecodeError as exc:
            last_decode_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise ValueError(
                "The CSV file contains no readable rows or columns."
            ) from exc
        except pd.errors.ParserError as exc:
            raise ValueError(
                f"Malformed CSV format: unable to parse file structure ({exc})."
            ) from exc

    raise ValueError(
        f"Unable to decode file text with UTF-8 or Latin-1 encoding ({last_decode_error})."
    )


def load_csv_dataset(
    source: Union[Path, BinaryIO, bytes],
    filename: Optional[str] = None,
    file_size_bytes: Optional[int] = None,
) -> DatasetLoadResult:
    """
    Load a CSV dataset into a Pandas DataFrame and extract non-mutating metadata.

    Raises:
        FileNotFoundError: If a Path source does not exist.
        ValueError: If the file is not a CSV, is empty, cannot be parsed, or lacks columns.
    """
    raw_bytes, resolved_name = _extract_raw_bytes(source, filename)

    if not resolved_name.lower().endswith(".csv"):
        raise ValueError(
            f"Unsupported file format for '{resolved_name}'. Please provide a .csv file."
        )

    size_bytes = file_size_bytes if file_size_bytes is not None else len(raw_bytes)
    if size_bytes == 0 or not raw_bytes.strip():
        raise ValueError(f"The file '{resolved_name}' is empty.")

    df = _decode_and_read_csv(raw_bytes)

    if df.empty:
        raise ValueError(
            f"The dataset '{resolved_name}' has headers but contains 0 data rows."
        )

    if df.shape[1] < 2:
        raise ValueError(
            f"The dataset '{resolved_name}' has only {df.shape[1]} column. "
            "Time series forecasting requires at least a date/time column and a target column."
        )

    # Reject completely unnamed/corrupt headers when every column is blank or Unnamed
    if all(str(col).strip() == "" for col in df.columns):
        raise ValueError("The CSV file has missing column headers.")

    return DatasetLoadResult(
        dataframe=df,
        filename=resolved_name,
        size_bytes=size_bytes,
        row_count=int(df.shape[0]),
        column_count=int(df.shape[1]),
        column_names=[str(col) for col in df.columns],
        dtypes={str(col): str(dtype) for col, dtype in df.dtypes.items()},
        memory_usage_bytes=int(df.memory_usage(deep=True).sum()),
    )


def _try_parse_datetime_series(series: pd.Series) -> Tuple[Optional[pd.Series], int, float]:
    """
    Attempt to parse a series as datetimes without mutating the original series.

    Plain numeric or boolean columns are rejected so integers (e.g., sales counts)
    are not mistakenly interpreted as nanosecond Unix epochs.
    """
    non_null = series.dropna()
    if non_null.empty:
        return None, 0, 0.0

    if pd.api.types.is_bool_dtype(series):
        return None, int(len(non_null)), 0.0

    if pd.api.types.is_datetime64_any_dtype(series):
        return series, 0, 1.0

    if pd.api.types.is_numeric_dtype(series):
        return None, int(len(non_null)), 0.0

    as_str = non_null.astype(str).str.strip()
    try:
        parsed = pd.to_datetime(as_str, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        parsed = pd.to_datetime(as_str, errors="coerce")

    valid_count = int(parsed.notna().sum())
    total_non_null = int(len(non_null))
    invalid_count = total_non_null - valid_count
    success_rate = valid_count / total_non_null if total_non_null > 0 else 0.0
    return parsed, invalid_count, success_rate


def infer_candidate_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Identify likely date/time columns and numeric target columns as UI defaults.

    All columns remain selectable by the user; these lists only order smart defaults.
    """
    date_candidates: List[str] = []
    numeric_candidates: List[str] = []

    for col in df.columns:
        col_name = str(col)
        series = df[col]

        if pd.api.types.is_datetime64_any_dtype(series):
            date_candidates.append(col_name)
        elif not pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            sample = series.dropna().head(50)
            if not sample.empty:
                _, _, rate = _try_parse_datetime_series(sample)
                if rate >= 0.8 or (_DATE_NAME_HINT.search(col_name) and rate >= 0.5):
                    date_candidates.append(col_name)

        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numeric_candidates.append(col_name)
        elif series.dtype == object or pd.api.types.is_string_dtype(series):
            sample = series.dropna().head(50)
            if not sample.empty:
                coerced = pd.to_numeric(sample, errors="coerce")
                if coerced.notna().mean() >= 0.8:
                    numeric_candidates.append(col_name)

    return date_candidates, numeric_candidates


def validate_dataset(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
) -> DatasetValidationReport:
    """
    Validate a DataFrame against selected date/time and numeric target columns.

    Checks:
    - Column existence and distinctness
    - Date column validity
    - Target column numeric validity
    - Missing values across all columns
    - Duplicate rows and duplicate timestamps
    """
    errors: List[str] = []
    warnings: List[str] = []

    if date_column not in df.columns:
        errors.append(f"Selected date column '{date_column}' was not found in the dataset.")
    if target_column not in df.columns:
        errors.append(f"Selected target column '{target_column}' was not found in the dataset.")
    if date_column == target_column:
        errors.append("Date/time column and target column must be different.")

    if errors:
        return DatasetValidationReport(
            is_valid=False,
            date_column=date_column,
            target_column=target_column,
            date_valid=False,
            date_parse_success_rate=0.0,
            invalid_date_count=0,
            target_valid=False,
            non_numeric_target_count=0,
            missing_values_total=int(df.isna().sum().sum()),
            duplicate_rows_count=int(df.duplicated().sum()),
            errors=errors,
            warnings=warnings,
        )

    # 1. Validate Date/Time column
    date_series = df[date_column]
    date_non_null = date_series.dropna()
    parsed_dates, invalid_date_count, date_rate = _try_parse_datetime_series(date_series)

    date_valid = False
    if date_non_null.empty:
        errors.append(f"Date column '{date_column}' contains only missing values.")
    elif parsed_dates is None:
        errors.append(
            f"Date column '{date_column}' (dtype: {date_series.dtype}) does not contain valid date/time values."
        )
    elif invalid_date_count > 0:
        errors.append(
            f"Date column '{date_column}' contains {invalid_date_count} invalid or unparseable date value(s)."
        )
    else:
        date_valid = True

    if date_series.isna().any():
        missing_dates = int(date_series.isna().sum())
        warnings.append(
            f"Date column '{date_column}' has {missing_dates} missing value(s)."
        )

    # 2. Validate Target column
    target_series = df[target_column]
    target_non_null = target_series.dropna()
    target_valid = False
    non_numeric_target_count = 0

    if target_non_null.empty:
        errors.append(f"Target column '{target_column}' contains only missing values.")
    elif pd.api.types.is_bool_dtype(target_series):
        non_numeric_target_count = int(len(target_non_null))
        errors.append(
            f"Target column '{target_column}' is boolean. Please select a numeric forecasting target."
        )
    elif pd.api.types.is_datetime64_any_dtype(target_series):
        non_numeric_target_count = int(len(target_non_null))
        errors.append(
            f"Target column '{target_column}' is a datetime column. Please select a numeric forecasting target."
        )
    elif pd.api.types.is_numeric_dtype(target_series):
        target_valid = True
    else:
        coerced = pd.to_numeric(target_non_null, errors="coerce")
        non_numeric_target_count = int(coerced.isna().sum())
        if non_numeric_target_count > 0:
            errors.append(
                f"Target column '{target_column}' contains {non_numeric_target_count} non-numeric value(s)."
            )
        else:
            target_valid = True
            warnings.append(
                f"Target column '{target_column}' is stored as text ({target_series.dtype}) "
                "but all non-null values are numeric."
            )

    if target_series.isna().any():
        missing_target = int(target_series.isna().sum())
        warnings.append(
            f"Target column '{target_column}' has {missing_target} missing value(s)."
        )

    # 3. Missing values & duplicate detection
    missing_counts = df.isna().sum()
    missing_by_column = {
        str(col): int(count)
        for col, count in missing_counts.items()
        if int(count) > 0
    }
    missing_values_total = int(sum(missing_by_column.values()))
    if missing_values_total > 0:
        warnings.append(
            f"Detected {missing_values_total} missing value(s) across {len(missing_by_column)} column(s)."
        )

    duplicate_rows_count = int(df.duplicated().sum())
    if duplicate_rows_count > 0:
        warnings.append(f"Detected {duplicate_rows_count} exact duplicate row(s).")

    duplicate_timestamp_count = 0
    if parsed_dates is not None and date_valid:
        duplicate_timestamp_count = int(parsed_dates.duplicated().sum())
        if duplicate_timestamp_count > 0:
            warnings.append(
                f"Detected {duplicate_timestamp_count} duplicate timestamp(s) in '{date_column}'."
            )

    is_valid = date_valid and target_valid and len(errors) == 0

    return DatasetValidationReport(
        is_valid=is_valid,
        date_column=date_column,
        target_column=target_column,
        date_valid=date_valid,
        date_parse_success_rate=date_rate,
        invalid_date_count=invalid_date_count,
        target_valid=target_valid,
        non_numeric_target_count=non_numeric_target_count,
        missing_values_total=missing_values_total,
        missing_by_column=missing_by_column,
        duplicate_rows_count=duplicate_rows_count,
        duplicate_timestamp_count=duplicate_timestamp_count,
        errors=errors,
        warnings=warnings,
    )


def build_column_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build a non-mutating column metadata summary table for display in the UI."""
    total_rows = len(df)
    records = []
    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        non_null = total_rows - missing
        missing_pct = round((missing / total_rows) * 100, 2) if total_rows > 0 else 0.0
        records.append(
            {
                "Column Name": str(col),
                "Data Type": str(series.dtype),
                "Non-Null Count": non_null,
                "Missing Values": missing,
                "Missing (%)": missing_pct,
                "Unique Values": int(series.nunique(dropna=True)),
            }
        )
    return pd.DataFrame(records)
