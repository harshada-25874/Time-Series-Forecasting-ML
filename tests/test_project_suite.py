"""
Comprehensive end-to-end verification suite covering all 18 testing requirements
for Time Series Forecasting Using Machine Learning.

Run from TimeSeriesForecasting/:
    .\\venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure Keras cache path is always writable even in restricted environments
os.environ.setdefault("KERAS_HOME", str(Path(tempfile.gettempdir()) / "tsf_keras_cache"))

from backend.dataset_manager import (
    infer_candidate_columns,
    list_sample_datasets,
    load_csv_dataset,
    validate_dataset,
)
from backend.eda import run_eda_analysis
from backend.feature_engineering import (
    FeatureEngineeringConfig,
    create_sequence_windows,
    generate_features,
    get_available_numeric_predictors,
)
from backend.forecaster import (
    collect_available_trained_models,
    detect_forecast_frequency,
    generate_future_forecast,
    generate_future_timestamps,
)
from backend.model_evaluator import (
    EvaluationSplitConfig,
    evaluate_all_models,
    prepare_evaluation_splits,
    rank_comparison_report,
)
from backend.model_trainer import (
    MODEL_CATALOG,
    TrainingHyperparameters,
    list_saved_model_artifacts,
    predict_with_saved_model,
    prepare_model_inputs,
    train_single_model,
)
from backend.preprocessing import PreprocessingConfig, run_preprocessing_pipeline
from backend.report_generator import (
    REPORT_FORMATS,
    build_report_payload,
    list_saved_reports,
    render_report_bytes,
    save_report_artifact,
)
from frontend.comparison_charts import (
    build_individual_actual_vs_predicted_chart,
    build_mae_rmse_training_time_chart,
    build_metric_comparison_chart,
)
from frontend.eda_charts import (
    build_autocorrelation_chart,
    build_correlation_heatmap,
    build_decomposition_chart,
    build_distribution_histogram,
    build_historical_line_chart,
    build_matplotlib_diagnostic_figure,
    build_outlier_boxplot,
    build_rolling_stats_chart,
    build_seasonal_profile_chart,
)
from models.base import compute_forecast_metrics


class TimeSeriesForecastingTestSuite(unittest.TestCase):
    """End-to-end functional, numerical, leakage, and UI integration tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.datasets_dir = PROJECT_ROOT / "datasets"
        cls.sales_res = load_csv_dataset(cls.datasets_dir / "daily_sales_forecasting.csv")
        cls.elec_res = load_csv_dataset(
            cls.datasets_dir / "electricity_consumption_forecasting.csv"
        )
        cls.wx_res = load_csv_dataset(cls.datasets_dir / "weather_forecasting.csv")

    # 1. Test application startup
    def test_01_application_startup(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
        self.assertFalse(at.exception, f"Startup exception: {at.exception}")
        self.assertFalse(at.error, f"Startup error: {at.error}")
        self.assertEqual(at.session_state["total_datasets"], 3)

    # 2. Test CSV file uploads
    def test_02_csv_file_uploads(self) -> None:
        samples = list_sample_datasets(self.datasets_dir)
        self.assertEqual(len(samples), 3)
        self.assertEqual(self.sales_res.row_count, 731)
        self.assertEqual(self.elec_res.row_count, 1440)
        self.assertEqual(self.wx_res.row_count, 731)

        custom_csv = b"period_dt,region,metric_val\n2024-01-01,A,12.5\n2024-01-02,B,15.0\n"
        loaded = load_csv_dataset(custom_csv, filename="arbitrary.csv")
        self.assertEqual(loaded.filename, "arbitrary.csv")
        self.assertEqual(loaded.column_names, ["period_dt", "region", "metric_val"])
        date_cands, num_cands = infer_candidate_columns(loaded.dataframe)
        self.assertIn("period_dt", date_cands)
        self.assertIn("metric_val", num_cands)

    # 3. Test invalid file uploads
    def test_03_invalid_file_uploads(self) -> None:
        for bad_bytes, fname in [
            (b"", "empty.csv"),
            (b"date,value\n", "headers_only.csv"),
            (b"single_col\n1\n2\n", "one_col.csv"),
            (b"a,b\n1,2\n", "wrong_ext.xlsx"),
            (b'a,b\n1,"unclosed_quote\n', "malformed.csv"),
        ]:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {fname}"):
                load_csv_dataset(bad_bytes, filename=fname)

    # 4. Test missing values
    def test_04_missing_values(self) -> None:
        df = pd.DataFrame(
            {
                "dt": pd.date_range("2024-01-01", periods=10, freq="D").astype(str),
                "val": [10.0, 12.0, np.nan, 16.0, 18.0, 20.0, 22.0, np.nan, 26.0, 28.0],
            }
        )
        rep = validate_dataset(df, "dt", "val")
        self.assertTrue(rep.is_valid)
        self.assertEqual(rep.missing_values_total, 2)

        for strategy in (
            "Forward Fill (ffill)",
            "Backward Fill (bfill)",
            "Mean Imputation (Fit on Train Split)",
            "Linear Interpolation (Time-Series, Split-Safe)",
        ):
            res = run_preprocessing_pipeline(
                df,
                "dt",
                "val",
                PreprocessingConfig(train_ratio=0.7, missing_strategy=strategy),
            )
            self.assertEqual(res.missing_values_after, 0)
            self.assertEqual(res.missing_values_handled, 2)

        # Verify mean imputation does not leak test split values into train
        df_ext = df.copy()
        df_ext.loc[9, "val"] = 1_000_000.0
        res_base = run_preprocessing_pipeline(
            df, "dt", "val", PreprocessingConfig(train_ratio=0.7, missing_strategy="Mean Imputation (Fit on Train Split)")
        )
        res_ext = run_preprocessing_pipeline(
            df_ext, "dt", "val", PreprocessingConfig(train_ratio=0.7, missing_strategy="Mean Imputation (Fit on Train Split)")
        )
        self.assertEqual(res_base.fitted_train_mean, res_ext.fitted_train_mean)

    # 5. Test duplicate timestamps
    def test_05_duplicate_timestamps(self) -> None:
        df = pd.DataFrame(
            {
                "dt": ["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03", "2024-01-04"],
                "val": [10.0, 20.0, 30.0, 40.0, 50.0],
            }
        )
        val_rep = validate_dataset(df, "dt", "val")
        self.assertEqual(val_rep.duplicate_timestamp_count, 1)

        agg_res = run_preprocessing_pipeline(
            df,
            "dt",
            "val",
            PreprocessingConfig(duplicate_strategy="Aggregate Duplicates (Mean for Numeric Columns)"),
        )
        self.assertEqual(agg_res.duplicate_timestamps_detected, 1)
        self.assertEqual(agg_res.duplicate_records_handled, 1)
        self.assertEqual(agg_res.final_row_count, 4)
        self.assertAlmostEqual(float(agg_res.after_df.loc[1, "val"]), 25.0)

    # 6. Test incorrect date formats
    def test_06_incorrect_date_formats(self) -> None:
        bad_dates = pd.DataFrame(
            {"dt": ["2024-01-01", "not-a-date", "2024-01-03"], "val": [1.0, 2.0, 3.0]}
        )
        rep = validate_dataset(bad_dates, "dt", "val")
        self.assertFalse(rep.is_valid)
        self.assertFalse(rep.date_valid)
        self.assertEqual(rep.invalid_date_count, 1)

        # Numeric column chosen as date must be rejected
        num_as_date = pd.DataFrame({"num": [10, 20, 30], "val": [1.0, 2.0, 3.0]})
        rep_num = validate_dataset(num_as_date, "num", "val")
        self.assertFalse(rep_num.is_valid)
        self.assertFalse(rep_num.date_valid)

    # 7. Test numerical target validation
    def test_07_numerical_target_validation(self) -> None:
        df = pd.DataFrame(
            {
                "dt": ["2024-01-01", "2024-01-02", "2024-01-03"],
                "text_col": ["low", "medium", "high"],
                "bool_col": [True, False, True],
                "num_str": ["10.5", "20.5", "30.5"],
            }
        )
        self.assertFalse(validate_dataset(df, "dt", "text_col").target_valid)
        self.assertFalse(validate_dataset(df, "dt", "bool_col").target_valid)
        self.assertTrue(validate_dataset(df, "dt", "num_str").target_valid)

    # 8. Test preprocessing functionality
    def test_08_preprocessing_functionality(self) -> None:
        raw = self.sales_res.dataframe.sample(frac=1.0, random_state=7).reset_index(drop=True)
        raw_snapshot = raw.copy(deep=True)
        res = run_preprocessing_pipeline(
            raw,
            "sale_date",
            "daily_revenue",
            PreprocessingConfig(
                train_ratio=0.80,
                outlier_method="IQR (Interquartile Range)",
                outlier_strategy="Clip to Train Bounds (Winsorize)",
            ),
        )
        pd.testing.assert_frame_equal(raw, raw_snapshot)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(res.after_df["sale_date"]))
        self.assertTrue(res.after_df["sale_date"].is_monotonic_increasing)
        self.assertEqual(res.original_row_count, 731)
        self.assertEqual(res.final_row_count, 731)
        self.assertEqual(res.frequency_report.irregular_interval_count, 0)

    # 9. Test EDA charts
    def test_09_eda_charts(self) -> None:
        prep = run_preprocessing_pipeline(
            self.elec_res.dataframe, "timestamp", "consumption_kwh", PreprocessingConfig()
        )
        eda = run_eda_analysis(
            prep.after_df,
            "timestamp",
            "consumption_kwh",
            prep.after_df["timestamp"].min(),
            prep.after_df["timestamp"].max(),
            rolling_window=12,
            max_lags=24,
        )
        self.assertEqual(eda.stats.count, 1440)
        self.assertTrue(eda.seasonality.available)
        self.assertEqual(eda.seasonality.seasonal_period, 24)
        self.assertTrue(eda.autocorrelation.available)
        self.assertIsNotNone(eda.correlation_matrix)

        for fig in (
            build_historical_line_chart(eda),
            build_distribution_histogram(eda),
            build_outlier_boxplot(eda),
            build_rolling_stats_chart(eda),
            build_decomposition_chart(eda),
            build_seasonal_profile_chart(eda),
            build_autocorrelation_chart(eda),
            build_correlation_heatmap(eda.correlation_matrix),
        ):
            self.assertGreater(len(fig.data), 0)

        mpl_fig = build_matplotlib_diagnostic_figure(eda)
        plt.close(mpl_fig)

    # 10. Test feature engineering
    def test_10_feature_engineering(self) -> None:
        prep = run_preprocessing_pipeline(
            self.sales_res.dataframe, "sale_date", "daily_revenue", PreprocessingConfig()
        )
        prep_copy = prep.after_df.copy(deep=True)
        extra_cols = get_available_numeric_predictors(prep.after_df, "sale_date", "daily_revenue")
        fe = generate_features(
            prep.after_df,
            "sale_date",
            "daily_revenue",
            FeatureEngineeringConfig(
                lags=(1, 2, 3, 7),
                rolling_windows=(3, 7),
                extra_numeric_cols=tuple(extra_cols),
                scaler_name="StandardScaler (Train-Fitted)",
            ),
            split_cutoff_timestamp=prep.split_cutoff_timestamp,
        )
        pd.testing.assert_frame_equal(prep.after_df, prep_copy)
        self.assertEqual(fe.warmup_rows_removed, 7)
        self.assertEqual(fe.rows_after, 724)
        for col in ("lag_1", "lag_2", "lag_3", "lag_7", "rolling_mean_3", "rolling_std_7", "date_year", "date_quarter"):
            self.assertIn(col, fe.feature_names)
        seq_x, seq_y = create_sequence_windows(fe.X_train.to_numpy(), fe.y_train.to_numpy(), lookback=5)
        self.assertEqual(seq_x.shape[1:], (5, len(fe.feature_names)))
        self.assertEqual(len(seq_x), len(seq_y))

    # 11. Test all six forecasting models
    def test_11_all_six_forecasting_models(self) -> None:
        prepared = prepare_model_inputs(
            active_df=self.sales_res.dataframe,
            date_column="sale_date",
            target_column="daily_revenue",
            train_ratio=0.80,
        )
        hparams = TrainingHyperparameters(
            random_state=42, rf_n_estimators=25, xgb_n_estimators=25, rnn_lookback=7, rnn_units=16, rnn_epochs=3
        )
        with tempfile.TemporaryDirectory() as tmp:
            save_dir = Path(tmp)
            for spec in MODEL_CATALOG:
                res = train_single_model(spec.key, prepared, hparams, save_dir=save_dir)
                self.assertEqual(res.status, "Trained")
                self.assertEqual(len(res.y_pred), len(res.y_test))
                self.assertTrue(np.all(np.isfinite(res.y_pred)))
                self.assertIsNotNone(res.artifact_path)
                self.assertTrue(res.artifact_path.is_file())

                if spec.key == "arima":
                    reloaded = predict_with_saved_model(res.artifact_path, steps=len(res.y_test))
                else:
                    reloaded = predict_with_saved_model(
                        res.artifact_path, X_input=prepared.X_test, X_history=prepared.X_train
                    )
                self.assertTrue(np.allclose(res.y_pred, reloaded, atol=1e-3))
            self.assertEqual(len(list_saved_model_artifacts(save_dir)), 6)

    # 12. Test chronological data splitting
    def test_12_chronological_data_splitting(self) -> None:
        splits = prepare_evaluation_splits(
            active_df=self.sales_res.dataframe,
            date_column="sale_date",
            target_column="daily_revenue",
            split_config=EvaluationSplitConfig(train_ratio=0.70, val_ratio=0.15),
        )
        self.assertLess(splits.ml_train_timestamps.max(), splits.ml_val_timestamps.min())
        self.assertLess(splits.ml_val_timestamps.max(), splits.ml_test_timestamps.min())
        self.assertEqual(len(splits.uni_test_y), len(splits.y_test))
        self.assertTrue(np.allclose(splits.uni_test_y.to_numpy(), splits.common_y_test))

    # 13. Test MAE, RMSE and MAPE calculations
    def test_13_mae_rmse_mape_calculations(self) -> None:
        y_true = np.array([100.0, 200.0, 0.0, 400.0])
        y_pred = np.array([110.0, 180.0, 10.0, 420.0])
        m = compute_forecast_metrics(y_true, y_pred)
        # MAE = (10 + 20 + 10 + 20)/4 = 15.0
        self.assertAlmostEqual(m["MAE"], 15.0)
        # RMSE = sqrt((100 + 400 + 100 + 400)/4) = sqrt(250)
        self.assertAlmostEqual(m["RMSE"], float(np.sqrt(250.0)))
        # Non-zero MAPE = (10/100 + 20/200 + 20/400)/3 * 100 = 8.3333...%
        self.assertAlmostEqual(m["MAPE (%)"], (0.1 + 0.1 + 0.05) / 3.0 * 100.0)
        self.assertEqual(int(m["zero_actual_count"]), 1)

        all_zero = compute_forecast_metrics(np.zeros(4), np.array([0.0, 1.0, 0.0, 1.0]))
        self.assertIsNone(all_zero["MAPE (%)"])

    # 14. Test model comparison
    def test_14_model_comparison(self) -> None:
        splits = prepare_evaluation_splits(
            active_df=self.sales_res.dataframe,
            date_column="sale_date",
            target_column="daily_revenue",
            split_config=EvaluationSplitConfig(train_ratio=0.70, val_ratio=0.15),
        )
        hparams = TrainingHyperparameters(
            random_state=42, rf_n_estimators=25, xgb_n_estimators=25, rnn_lookback=7, rnn_units=16, rnn_epochs=3
        )
        report = evaluate_all_models(splits, hparams, selected_metric="RMSE")
        self.assertEqual(len(report.entries), 6)
        self.assertTrue(all(e.status == "Evaluated" for e in report.entries))
        self.assertIsNotNone(report.best_model_name)
        self.assertGreater(len(build_metric_comparison_chart(report).data), 0)
        self.assertGreater(len(build_mae_rmse_training_time_chart(report).data), 0)
        self.assertGreater(
            len(build_individual_actual_vs_predicted_chart(report.entries[0], "daily_revenue").data), 0
        )

        reranked = rank_comparison_report(report, "MAE")
        self.assertEqual(reranked.selected_metric, "MAE")
        self.assertIsNotNone(reranked.best_model_name)

    # 15. Test future forecasting
    def test_15_future_forecasting(self) -> None:
        prep = run_preprocessing_pipeline(
            self.sales_res.dataframe, "sale_date", "daily_revenue", PreprocessingConfig()
        )
        prepared = prepare_model_inputs(
            active_df=self.sales_res.dataframe,
            date_column="sale_date",
            target_column="daily_revenue",
            preprocessed_df=prep.after_df,
            preprocessing_result=prep,
        )
        hparams = TrainingHyperparameters(random_state=42, rf_n_estimators=25, rnn_lookback=7, rnn_units=16, rnn_epochs=3)
        with tempfile.TemporaryDirectory() as tmp:
            save_dir = Path(tmp)
            trained = {
                key: train_single_model(key, prepared, hparams, save_dir=save_dir)
                for key in ("arima", "random_forest", "lstm")
            }
            cands = collect_available_trained_models(save_dir, trained_models=trained)
            for cand in cands:
                ff = generate_future_forecast(
                    candidate=cand,
                    historical_df=prep.after_df,
                    date_column="sale_date",
                    target_column="daily_revenue",
                    horizon=10,
                    frequency_choice="Auto-Detected",
                )
                self.assertEqual(len(ff.forecast_values), 10)
                self.assertTrue(np.all(np.isfinite(ff.forecast_values)))
                self.assertGreater(ff.future_timestamps.iloc[0], prep.after_df["sale_date"].max())

        freq_lbl, _ = detect_forecast_frequency(pd.to_datetime(self.elec_res.dataframe["timestamp"]))
        self.assertEqual(freq_lbl, "Hourly")

    # 16. Test CSV downloads & report exports
    def test_16_csv_downloads_and_reports(self) -> None:
        payload = build_report_payload(
            sections=["Dataset Summary"],
            active_meta={
                "filename": "daily_sales_forecasting.csv",
                "row_count": 731,
                "column_count": 5,
                "size_formatted": "24.95 KB",
            },
            date_col="sale_date",
            target_col="daily_revenue",
        )
        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp)
            for fmt in REPORT_FORMATS:
                data_bytes, fname, _ = render_report_bytes(payload, fmt)
                self.assertGreater(len(data_bytes), 0)
                saved = save_report_artifact(res_dir, data_bytes, fname)
                self.assertTrue(saved.is_file())
            self.assertEqual(len(list_saved_reports(res_dir)), len(REPORT_FORMATS))

    # 17. Test navigation and session state
    def test_17_navigation_and_session_state(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
        at.sidebar.radio("sidebar_nav_radio").set_value("Dataset Upload").run(timeout=30)
        at.selectbox("sample_dataset_selector").set_value("Weather Forecasting").run(timeout=30)
        at.button("load_sample_dataset_btn").click().run(timeout=30)
        self.assertEqual(at.session_state["selected_date_col"], "observation_date")

        # Forecast must be blocked before training a model
        at.sidebar.radio("sidebar_nav_radio").set_value("Future Forecasting").run(timeout=30)
        self.assertFalse(any(b.key == "generate_forecast_btn" for b in at.button))

        # Preprocessing settings must persist across navigation
        at.sidebar.radio("sidebar_nav_radio").set_value("Data Preprocessing").run(timeout=30)
        at.slider("prep_train_split").set_value(75).run(timeout=30)
        at.button("prep_apply_btn").click().run(timeout=30)
        at.sidebar.radio("sidebar_nav_radio").set_value("Home Dashboard").run(timeout=30)
        at.sidebar.radio("sidebar_nav_radio").set_value("Data Preprocessing").run(timeout=30)
        self.assertEqual(at.slider("prep_train_split").value, 75)

    # 18. Test error handling
    def test_18_error_handling(self) -> None:
        for bad_h in (0, -2, 500):
            with self.assertRaises(ValueError):
                generate_future_timestamps(pd.Timestamp("2024-12-31"), horizon=bad_h, frequency_choice="Daily")

        # Verify failed model isolation in model evaluator (too few rows for ARIMA < 10)
        tiny = pd.DataFrame(
            {
                "dt": pd.date_range("2024-01-01", periods=21, freq="D"),
                "y": np.arange(1.0, 22.0),
            }
        )
        # Force 45% train ratio (< 10 train rows after warm-up) or check prepare_evaluation_splits validation
        with self.assertRaises(ValueError):
            prepare_evaluation_splits(tiny, "dt", "y", EvaluationSplitConfig(train_ratio=0.20, val_ratio=0.10))

        with self.assertRaises(ValueError):
            build_report_payload(sections=["Dataset Summary"])


if __name__ == "__main__":
    unittest.main()
