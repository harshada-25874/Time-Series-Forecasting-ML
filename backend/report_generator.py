"""
Reusable backend module for generating, formatting, and persisting forecasting reports.

All report sections are assembled strictly from actual session outputs (uploaded dataset
metadata, preprocessing summaries, EDA observations, model evaluation metrics, and future
forecasts) without any fabricated or hardcoded numbers.
"""

from __future__ import annotations

import html
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from backend.dataset_manager import DatasetValidationReport
from backend.eda import EDAReport
from backend.forecaster import FutureForecastResult
from backend.model_evaluator import ModelComparisonReport
from backend.preprocessing import PreprocessingResult
from models.base import ModelTrainingResult

REPORT_SECTIONS: tuple[str, ...] = (
    "Dataset Summary",
    "Preprocessing Log",
    "EDA Diagnostics",
    "Model Comparison Metrics",
    "Future Forecast Table",
)

REPORT_FORMATS: tuple[str, ...] = (
    "HTML Report",
    "JSON",
    "CSV",
    "Markdown Summary",
)


def build_report_payload(
    sections: List[str],
    active_meta: Optional[Dict[str, Any]] = None,
    date_col: Optional[str] = None,
    target_col: Optional[str] = None,
    validation_report: Optional[DatasetValidationReport] = None,
    prep_result: Optional[PreprocessingResult] = None,
    eda_report: Optional[EDAReport] = None,
    trained_models: Optional[Dict[str, ModelTrainingResult]] = None,
    comparison_report: Optional[ModelComparisonReport] = None,
    forecast_result: Optional[FutureForecastResult] = None,
) -> Dict[str, Any]:
    """Assemble a structured report dictionary strictly from real session results."""
    if not sections:
        raise ValueError("Please select at least one report section to include.")

    payload: Dict[str, Any] = {
        "project": "Time Series Forecasting Using Machine Learning",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "included_sections": list(sections),
        "sections": {},
    }

    if "Dataset Summary" in sections and active_meta is not None:
        payload["sections"]["Dataset Summary"] = {
            "filename": active_meta.get("filename"),
            "rows": active_meta.get("row_count"),
            "columns": active_meta.get("column_count"),
            "size": active_meta.get("size_formatted"),
            "date_column": date_col,
            "target_column": target_col,
            "validation_passed": validation_report.is_valid if validation_report else None,
            "missing_values_total": validation_report.missing_values_total if validation_report else None,
            "duplicate_rows": validation_report.duplicate_rows_count if validation_report else None,
        }

    if "Preprocessing Log" in sections and prep_result is not None:
        payload["sections"]["Preprocessing Log"] = {
            "original_row_count": prep_result.original_row_count,
            "final_row_count": prep_result.final_row_count,
            "missing_values_before": prep_result.missing_values_before,
            "missing_values_after": prep_result.missing_values_after,
            "missing_values_handled": prep_result.missing_values_handled,
            "duplicate_records_handled": prep_result.duplicate_records_handled,
            "outliers_detected": prep_result.outliers_detected,
            "outliers_handled": prep_result.outliers_handled,
            "inferred_frequency": prep_result.frequency_report.inferred_freq,
            "dominant_interval": prep_result.frequency_report.dominant_interval,
            "irregular_intervals": prep_result.frequency_report.irregular_interval_count,
            "notes": list(prep_result.notes),
        }

    if "EDA Diagnostics" in sections and eda_report is not None:
        stats = eda_report.stats
        payload["sections"]["EDA Diagnostics"] = {
            "observations": stats.count,
            "mean": stats.mean,
            "median": stats.median,
            "minimum": stats.minimum,
            "maximum": stats.maximum,
            "std_dev": stats.std_dev,
            "trend_direction": eda_report.trend.direction,
            "detected_frequency": eda_report.seasonality.detected_frequency_label,
            "seasonal_period": eda_report.seasonality.seasonal_period,
            "observations_summary": list(eda_report.observations_summary),
        }

    if "Model Comparison Metrics" in sections:
        if comparison_report is not None:
            payload["sections"]["Model Comparison Metrics"] = {
                "source": "Fair Train/Val/Test Model Comparison",
                "ranking_metric": comparison_report.selected_metric,
                "best_model": comparison_report.best_model_name,
                "best_metric_value": comparison_report.best_metric_value,
                "test_observations": comparison_report.test_row_count,
                "test_period": f"{comparison_report.common_test_start} to {comparison_report.common_test_end}",
                "table": comparison_report.comparison_df.to_dict(orient="records"),
                "explanation": comparison_report.explanation,
            }
        elif trained_models:
            rows = [
                {
                    "Model Name": res.model_name,
                    "Family": res.model_family,
                    "MAE": res.metrics.get("MAE"),
                    "RMSE": res.metrics.get("RMSE"),
                    "MAPE (%)": res.metrics.get("MAPE (%)"),
                    "Training Time (s)": round(res.training_time_seconds, 3),
                    "Status": res.status,
                }
                for res in trained_models.values()
            ]
            payload["sections"]["Model Comparison Metrics"] = {
                "source": "Model Training",
                "table": rows,
            }

    if "Future Forecast Table" in sections and forecast_result is not None:
        fc_df = forecast_result.forecast_df.copy()
        fc_df[forecast_result.date_column] = fc_df[forecast_result.date_column].astype(str)
        payload["sections"]["Future Forecast Table"] = {
            "model_name": forecast_result.model_name,
            "horizon": forecast_result.horizon,
            "frequency": forecast_result.used_frequency,
            "interval_method": forecast_result.interval_label,
            "rows": fc_df.to_dict(orient="records"),
            "disclaimer": (
                "Forecasts are model-based estimates derived from historical patterns and "
                "do not guarantee future outcomes."
            ),
        }

    if not payload["sections"]:
        raise ValueError(
            "None of the selected report sections have computed data yet. "
            "Run Dataset Upload, Preprocessing, Model Training/Comparison, or Future Forecasting first."
        )

    return payload


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a clean Markdown table without requiring tabulate."""
    if df.empty:
        return ""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(row[c]).replace("|", "\\|") for c in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _render_markdown(payload: Dict[str, Any]) -> str:
    """Format report payload as clean GitHub-flavored Markdown."""
    lines = [
        f"# {payload['project']}",
        f"_Generated (UTC): {payload['generated_at_utc']}_",
        "",
    ]
    sections = payload["sections"]

    if "Dataset Summary" in sections:
        ds = sections["Dataset Summary"]
        lines.extend(
            [
                "## Dataset Summary",
                f"- **Filename:** {ds['filename']}",
                f"- **Dimensions:** {ds['rows']} rows x {ds['columns']} columns ({ds['size']})",
                f"- **Date Column:** `{ds['date_column']}` | **Target Column:** `{ds['target_column']}`",
                f"- **Validation Passed:** {ds['validation_passed']}",
                "",
            ]
        )

    if "Preprocessing Log" in sections:
        pr = sections["Preprocessing Log"]
        lines.extend(
            [
                "## Preprocessing Summary",
                f"- **Rows:** {pr['original_row_count']} -> {pr['final_row_count']}",
                f"- **Missing Values Handled:** {pr['missing_values_handled']} (Before: {pr['missing_values_before']}, After: {pr['missing_values_after']})",
                f"- **Duplicates Handled:** {pr['duplicate_records_handled']}",
                f"- **Outliers Detected / Handled:** {pr['outliers_detected']} / {pr['outliers_handled']}",
                f"- **Dominant Interval:** {pr['dominant_interval']} (Irregular: {pr['irregular_intervals']})",
                "",
            ]
        )

    if "EDA Diagnostics" in sections:
        eda = sections["EDA Diagnostics"]
        lines.extend(
            [
                "## Exploratory Data Analysis",
                f"- **Observations:** {eda['observations']} | **Mean:** {eda['mean']:.4f} | **Median:** {eda['median']:.4f} | **Std Dev:** {eda['std_dev']:.4f}",
                f"- **Trend:** {eda['trend_direction']} | **Cadence:** {eda['detected_frequency']}",
                "",
            ]
        )
        for item in eda.get("observations_summary", []):
            lines.append(f"- {item}")
        lines.append("")

    if "Model Comparison Metrics" in sections:
        mc = sections["Model Comparison Metrics"]
        lines.append("## Model Comparison Metrics")
        if mc.get("best_model"):
            lines.append(
                f"- **Best Model ({mc['ranking_metric']}):** {mc['best_model']} ({mc['best_metric_value']:.4f})"
            )
        table_df = pd.DataFrame(mc.get("table", []))
        if not table_df.empty:
            lines.append("")
            lines.append(_df_to_markdown_table(table_df))
        if mc.get("explanation"):
            lines.extend(["", mc["explanation"]])
        lines.append("")

    if "Future Forecast Table" in sections:
        ff = sections["Future Forecast Table"]
        lines.extend(
            [
                "## Future Forecast",
                f"- **Model:** {ff['model_name']} | **Horizon:** {ff['horizon']} ({ff['frequency']})",
                f"- **Note:** {ff['disclaimer']}",
                "",
            ]
        )
        ff_df = pd.DataFrame(ff.get("rows", []))
        if not ff_df.empty:
            lines.append(_df_to_markdown_table(ff_df))
        lines.append("")

    return "\n".join(lines)


def _render_html(payload: Dict[str, Any]) -> str:
    """Format report payload as a self-contained styled HTML document."""
    sections = payload["sections"]
    body_parts = [
        f"<h1>{html.escape(payload['project'])}</h1>",
        f"<p class='meta'>Generated (UTC): {html.escape(payload['generated_at_utc'])}</p>",
    ]

    for sec_name, sec_data in sections.items():
        body_parts.append(f"<h2>{html.escape(sec_name)}</h2>")
        if sec_name in ("Model Comparison Metrics", "Future Forecast Table"):
            key_rows = sec_data.get("table") or sec_data.get("rows") or []
            meta_items = {k: v for k, v in sec_data.items() if k not in ("table", "rows")}
            if meta_items:
                body_parts.append("<ul>")
                for k, v in meta_items.items():
                    body_parts.append(f"<li><strong>{html.escape(str(k))}:</strong> {html.escape(str(v))}</li>")
                body_parts.append("</ul>")
            if key_rows:
                body_parts.append(pd.DataFrame(key_rows).to_html(index=False, border=0, classes="tsf-table"))
        else:
            body_parts.append("<ul>")
            for k, v in sec_data.items():
                body_parts.append(f"<li><strong>{html.escape(str(k))}:</strong> {html.escape(str(v))}</li>")
            body_parts.append("</ul>")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(payload['project'])} — Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #0F172A; margin: 2rem auto; max-width: 980px; line-height: 1.55; padding: 0 1rem; }}
  h1 {{ color: #1E3A8A; margin-bottom: 0.2rem; }}
  h2 {{ color: #2563EB; border-bottom: 1px solid #E2E8F0; padding-bottom: 0.3rem; margin-top: 1.8rem; }}
  .meta {{ color: #475569; font-size: 0.9rem; }}
  .tsf-table {{ width: 100%; border-collapse: collapse; margin-top: 0.75rem; font-size: 0.9rem; }}
  .tsf-table th, .tsf-table td {{ border: 1px solid #CBD5E1; padding: 0.45rem 0.65rem; text-align: left; }}
  .tsf-table th {{ background: #F1F5F9; }}
</style>
</head>
<body>
{''.join(body_parts)}
</body>
</html>"""


def _render_csv(payload: Dict[str, Any]) -> bytes:
    """Export tabular sections (Future Forecast & Model Comparison) cleanly as CSV."""
    sections = payload["sections"]
    buf = io.StringIO()

    wrote_anything = False
    if "Future Forecast Table" in sections and sections["Future Forecast Table"].get("rows"):
        buf.write("# Future Forecast Table\n")
        pd.DataFrame(sections["Future Forecast Table"]["rows"]).to_csv(buf, index=False)
        wrote_anything = True

    if "Model Comparison Metrics" in sections and sections["Model Comparison Metrics"].get("table"):
        if wrote_anything:
            buf.write("\n# Model Comparison Metrics\n")
        pd.DataFrame(sections["Model Comparison Metrics"]["table"]).to_csv(buf, index=False)
        wrote_anything = True

    if not wrote_anything:
        flat_rows = [
            {"Section": sec, "Field": k, "Value": str(v)}
            for sec, data in sections.items()
            for k, v in data.items()
        ]
        pd.DataFrame(flat_rows).to_csv(buf, index=False)

    return buf.getvalue().encode("utf-8")


def render_report_bytes(
    payload: Dict[str, Any],
    export_format: str,
) -> Tuple[bytes, str, str]:
    """Serialize report payload to (bytes, filename, mime_type)."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if export_format == "JSON":
        data = json.dumps(payload, indent=2, default=str).encode("utf-8")
        return data, f"forecast_report_{stamp}.json", "application/json"
    if export_format == "HTML Report":
        data = _render_html(payload).encode("utf-8")
        return data, f"forecast_report_{stamp}.html", "text/html"
    if export_format == "CSV":
        data = _render_csv(payload)
        return data, f"forecast_report_{stamp}.csv", "text/csv"
    if export_format == "Markdown Summary":
        data = _render_markdown(payload).encode("utf-8")
        return data, f"forecast_report_{stamp}.md", "text/markdown"
    raise ValueError(f"Unsupported report export format: {export_format}")


def save_report_artifact(results_dir: Path, data_bytes: bytes, filename: str) -> Path:
    """Persist a generated report file inside results/ and return its path."""
    results_dir.mkdir(parents=True, exist_ok=True)
    target = results_dir / filename
    target.write_bytes(data_bytes)
    return target


def list_saved_reports(results_dir: Path) -> List[Dict[str, Any]]:
    """Return metadata for report artifacts saved in results/."""
    if not results_dir.is_dir():
        return []
    files = [
        f
        for f in sorted(results_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        if f.is_file()
    ]
    return [
        {
            "filename": f.name,
            "path": f,
            "size_kb": round(f.stat().st_size / 1024, 2),
        }
        for f in files
    ]
