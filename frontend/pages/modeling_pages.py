"""
Modeling & reporting dashboard views: Model Training, Model Comparison, Future Forecasting, and Reports.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.components import (
    render_empty_state,
    render_page_header,
    render_plotly_placeholder,
)
from frontend.pages.data_pages import render_active_dataset_banner

if TYPE_CHECKING:
    from backend.feature_engineering import FeatureEngineeringResult
    from backend.forecaster import FutureForecastResult
    from backend.model_trainer import PreparedTrainingData, TrainingHyperparameters
    from backend.preprocessing import PreprocessingResult
    from models import ModelTrainingResult

_MODEL_COLORS: tuple[str, ...] = (
    "#2563EB",
    "#059669",
    "#D97706",
    "#7C3AED",
    "#DC2626",
    "#0891B2",
)


def _build_predictions_comparison_chart(
    trained_models: Dict[str, ModelTrainingResult],
    target_column: str,
) -> go.Figure:
    """Plot actual test values against real predictions for all trained models."""
    fig = go.Figure()

    first_res = next(iter(trained_models.values()))
    # Prefer an ML result for common test timeline if available, else first trained model
    anchor = next(
        (res for res in trained_models.values() if res.model_family != "statistical"),
        first_res,
    )
    fig.add_trace(
        go.Scatter(
            x=anchor.test_timestamps,
            y=anchor.y_test,
            mode="lines",
            name="Actual (Test Split)",
            line=dict(color="#0F172A", width=2.5),
        )
    )

    for idx, res in enumerate(trained_models.values()):
        color = _MODEL_COLORS[idx % len(_MODEL_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=res.test_timestamps,
                y=res.y_pred,
                mode="lines",
                name=f"{res.model_name} Prediction",
                line=dict(color=color, width=1.8, dash="dot" if res.model_family == "statistical" else "solid"),
            )
        )

    fig.update_layout(
        title=f"Actual vs. Predicted Values on Test Split ({target_column})",
        template="plotly_white",
        height=410,
        margin=dict(l=40, r=24, t=56, b=40),
        xaxis_title="Timestamp",
        yaxis_title=target_column,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
    )
    return fig


def _build_rnn_loss_chart(trained_models: Dict[str, ModelTrainingResult]) -> Optional[go.Figure]:
    """Plot real Keras training/validation loss curves for LSTM and GRU models."""
    rnn_results = [
        res
        for res in trained_models.values()
        if res.history and res.history.get("loss")
    ]
    if not rnn_results:
        return None

    fig = go.Figure()
    for idx, res in enumerate(rnn_results):
        color = _MODEL_COLORS[idx % len(_MODEL_COLORS)]
        losses = res.history["loss"]
        epochs = list(range(1, len(losses) + 1))
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=losses,
                mode="lines+markers",
                name=f"{res.model_name} Train Loss",
                line=dict(color=color, width=2),
            )
        )
        if "val_loss" in res.history:
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=res.history["val_loss"],
                    mode="lines",
                    name=f"{res.model_name} Val Loss",
                    line=dict(color=color, width=1.8, dash="dash"),
                )
            )

    fig.update_layout(
        title="Deep Learning Training & Validation Loss (MSE)",
        template="plotly_white",
        height=320,
        margin=dict(l=40, r=24, t=52, b=40),
        xaxis_title="Epoch",
        yaxis_title="Loss (MSE)",
        hovermode="x unified",
    )
    return fig


def _render_hyperparameter_controls(selected_keys: List[str]) -> "TrainingHyperparameters":
    """Render grouped hyperparameter inputs for the selected models."""
    from backend.model_trainer import TrainingHyperparameters
    from models import SUPPORTED_KERNELS, is_pmdarima_available

    with st.expander("Model Hyperparameters & Training Settings", expanded=False):
        random_state = int(
            st.number_input(
                "Reproducible Random Seed",
                min_value=0,
                max_value=99999,
                value=42,
                key="mt_random_seed",
            )
        )

        # Defaults
        arima_auto, arima_p, arima_d, arima_q = True, 1, 1, 1
        svr_kernel, svr_c, svr_eps = "rbf", 10.0, 0.1
        rf_est, rf_depth, rf_split = 200, 10, 2
        xgb_est, xgb_lr, xgb_depth = 200, 0.05, 5
        rnn_lookback, rnn_units, rnn_epochs, rnn_batch, rnn_lr = 10, 48, 25, 32, 0.001

        if "arima" in selected_keys:
            st.markdown("**ARIMA (Statsmodels)**")
            pmd_msg = "pmdarima detected" if is_pmdarima_available() else "AIC grid search fallback on y_train"
            arima_auto = st.checkbox(
                f"Enable Auto ARIMA order selection ({pmd_msg})",
                value=True,
                key="mt_arima_auto",
            )
            a1, a2, a3 = st.columns(3)
            arima_p = int(a1.number_input("AR (p)", 0, 10, 1, disabled=arima_auto, key="mt_arima_p"))
            arima_d = int(a2.number_input("Diff (d)", 0, 3, 1, disabled=arima_auto, key="mt_arima_d"))
            arima_q = int(a3.number_input("MA (q)", 0, 10, 1, disabled=arima_auto, key="mt_arima_q"))

        if "svr" in selected_keys:
            st.markdown("**Support Vector Regression (SVR)**")
            s1, s2, s3 = st.columns(3)
            svr_kernel = str(s1.selectbox("Kernel", options=SUPPORTED_KERNELS, index=0, key="mt_svr_kernel"))
            svr_c = float(s2.number_input("Regularization (C)", 0.01, 1000.0, 10.0, step=1.0, key="mt_svr_c"))
            svr_eps = float(s3.number_input("Epsilon", 0.001, 10.0, 0.1, step=0.05, key="mt_svr_eps"))

        if "random_forest" in selected_keys:
            st.markdown("**Random Forest Regressor**")
            r1, r2, r3 = st.columns(3)
            rf_est = int(r1.number_input("Trees (n_estimators)", 10, 1000, 200, step=50, key="mt_rf_est"))
            rf_depth = int(r2.number_input("Max Depth (0 = Unlimited)", 0, 50, 10, step=1, key="mt_rf_depth"))
            rf_split = int(r3.number_input("Min Samples Split", 2, 20, 2, step=1, key="mt_rf_split"))

        if "xgboost" in selected_keys:
            st.markdown("**XGBoost Regressor**")
            x1, x2, x3 = st.columns(3)
            xgb_est = int(x1.number_input("Estimators", 10, 1000, 200, step=50, key="mt_xgb_est"))
            xgb_lr = float(x2.slider("Learning Rate", 0.01, 0.50, 0.05, step=0.01, key="mt_xgb_lr"))
            xgb_depth = int(x3.number_input("Max Depth", 1, 15, 5, step=1, key="mt_xgb_depth"))

        if "lstm" in selected_keys or "gru" in selected_keys:
            st.markdown("**LSTM / GRU Sequence Networks (TensorFlow/Keras)**")
            d1, d2, d3, d4 = st.columns(4)
            rnn_lookback = int(d1.number_input("Lookback Window", 1, 60, 10, step=1, key="mt_rnn_lookback"))
            rnn_units = int(d2.number_input("Recurrent Units", 8, 256, 48, step=8, key="mt_rnn_units"))
            rnn_epochs = int(d3.number_input("Max Epochs", 2, 200, 25, step=5, key="mt_rnn_epochs"))
            rnn_batch = int(d4.selectbox("Batch Size", options=[8, 16, 32, 64], index=2, key="mt_rnn_batch"))
            rnn_lr = float(
                st.select_slider(
                    "RNN Learning Rate",
                    options=[0.0005, 0.001, 0.002, 0.005, 0.01],
                    value=0.001,
                    key="mt_rnn_lr",
                )
            )

    return TrainingHyperparameters(
        random_state=random_state,
        arima_auto=arima_auto,
        arima_p=arima_p,
        arima_d=arima_d,
        arima_q=arima_q,
        svr_kernel=svr_kernel,
        svr_c=svr_c,
        svr_epsilon=svr_eps,
        rf_n_estimators=rf_est,
        rf_max_depth=None if rf_depth == 0 else rf_depth,
        rf_min_samples_split=rf_split,
        xgb_n_estimators=xgb_est,
        xgb_learning_rate=xgb_lr,
        xgb_max_depth=xgb_depth,
        rnn_lookback=rnn_lookback,
        rnn_units=rnn_units,
        rnn_epochs=rnn_epochs,
        rnn_batch_size=rnn_batch,
        rnn_learning_rate=rnn_lr,
    )


def _on_select_all_toggle(all_labels: List[str]) -> None:
    """Sync multiselect options when the Select All checkbox changes."""
    if st.session_state.get("mt_select_all_models"):
        st.session_state["mt_selected_models_multi"] = list(all_labels)
    else:
        st.session_state["mt_selected_models_multi"] = list(all_labels[:3])


def render_model_training(base_dir: Optional[Path] = None) -> None:
    """Render the Model Training page for all six forecasting algorithms."""
    from backend.model_trainer import (
        MODEL_BY_KEY,
        MODEL_CATALOG,
        list_saved_model_artifacts,
        predict_with_saved_model,
        prepare_model_inputs,
        train_single_model,
    )

    resolved_base_dir = base_dir or Path(__file__).resolve().parents[2]
    models_dir = resolved_base_dir / "models"

    render_page_header(
        icon="🤖",
        title="Model Training",
        subtitle="Train ARIMA, SVR, Random Forest, XGBoost, LSTM, and GRU using chronological splits.",
        badge_text="Step 5 • Model Training",
    )
    render_active_dataset_banner()

    active_df: Optional[pd.DataFrame] = st.session_state.get("active_dataset_df")
    preprocessed_df: Optional[pd.DataFrame] = st.session_state.get("preprocessed_df")
    prep_result: Optional[PreprocessingResult] = st.session_state.get("preprocessing_result")
    fe_result: Optional[FeatureEngineeringResult] = st.session_state.get("feature_engineering_result")
    date_col: Optional[str] = st.session_state.get("selected_date_col")
    target_col: Optional[str] = st.session_state.get("selected_target_col")
    val_report = st.session_state.get("dataset_validation_report")

    if (active_df is None and preprocessed_df is None) or not date_col or not target_col:
        render_empty_state(
            icon="🤖",
            title="Dataset Required for Model Training",
            message=(
                "Upload or load a dataset on Dataset Upload (and optionally run Data Preprocessing "
                "and Feature Engineering) before training forecasting models."
            ),
            next_step="Go to Dataset Upload to select your CSV, date column, and target column",
        )
        return

    if val_report is not None and not val_report.is_valid:
        st.error(
            "Active dataset failed validation on Dataset Upload. Fix date/target column selections "
            "before training models."
        )
        return

    key_to_label = {spec.key: f"{spec.display_name} ({spec.library})" for spec in MODEL_CATALOG}
    label_to_key = {label: key for key, label in key_to_label.items()}
    all_labels = list(key_to_label.values())
    train_cfg = st.session_state.setdefault("training_settings", {})
    default_labels = [
        lbl for lbl in (train_cfg.get("selected_labels") or all_labels) if lbl in all_labels
    ] or all_labels

    left_col, right_col = st.columns([1.05, 1.95])
    with left_col:
        st.subheader("Select Models to Train")
        select_all_val = st.checkbox(
            "Select all 6 models",
            value=bool(train_cfg.get("select_all", True)),
            key="mt_select_all_models",
            on_change=_on_select_all_toggle,
            args=(all_labels,),
        )
        selected_labels = st.multiselect(
            "Forecasting Algorithms",
            options=all_labels,
            default=default_labels,
            key="mt_selected_models_multi",
        )
        selected_keys = [label_to_key[lbl] for lbl in selected_labels]

        train_pct = st.slider(
            "Chronological Train Split (% used if auto-preparing)",
            min_value=50,
            max_value=95,
            value=int(train_cfg.get("train_split_fallback", 80)),
            step=5,
            disabled=prep_result is not None,
            key="mt_train_split_fallback",
            help="Automatically uses your Data Preprocessing / Feature Engineering split when already run.",
        )

        hparams = _render_hyperparameter_controls(selected_keys)

        save_artifacts = st.checkbox(
            "Save trained models to `models/` for reuse",
            value=bool(train_cfg.get("save_models", True)),
            key="mt_save_models_chk",
        )
        force_retrain = st.checkbox(
            "Force re-train already trained models",
            value=False,
            key="mt_force_retrain_chk",
            help="When unchecked, models already trained with identical data & parameters are reused automatically.",
        )
        train_cfg.update(
            {
                "select_all": bool(select_all_val),
                "selected_labels": list(selected_labels),
                "train_split_fallback": int(train_pct),
                "save_models": bool(save_artifacts),
            }
        )

        btn1, btn2 = st.columns(2)
        with btn1:
            train_clicked = st.button(
                "Train Selected Models",
                disabled=len(selected_keys) == 0,
                width="stretch",
                key="start_training_btn",
            )
        with btn2:
            clear_clicked = st.button(
                "Clear Results",
                disabled=not st.session_state.get("trained_models"),
                width="stretch",
                key="clear_training_btn",
            )

        if clear_clicked:
            st.session_state["trained_models"] = {}
            st.session_state["trained_model_signatures"] = {}
            st.session_state["training_errors"] = {}
            st.session_state["prepared_training_data"] = None
            st.session_state["saved_prediction_preview"] = None
            st.rerun()

        if train_clicked:
            st.session_state["training_errors"] = {}
            st.session_state["saved_prediction_preview"] = None
            try:
                with st.spinner("Preparing chronological datasets and features..."):
                    prepared = prepare_model_inputs(
                        active_df=active_df,
                        date_column=date_col,
                        target_column=target_col,
                        preprocessed_df=preprocessed_df,
                        preprocessing_result=prep_result,
                        fe_result=fe_result,
                        train_ratio=train_pct / 100.0,
                    )
                    st.session_state["prepared_training_data"] = prepared
            except Exception as exc:
                st.session_state["training_errors"] = {"Input Preparation": str(exc)}
                prepared = None

            if prepared is not None:
                trained_map: Dict[str, ModelTrainingResult] = dict(
                    st.session_state.get("trained_models") or {}
                )
                sig_map: Dict[str, tuple] = dict(
                    st.session_state.get("trained_model_signatures") or {}
                )
                data_sig = (
                    st.session_state.get("active_dataset_source_id"),
                    date_col,
                    target_col,
                    len(prepared.X_train),
                    len(prepared.X_test),
                    tuple(prepared.X_train.columns),
                    float(prepared.uni_train_y.iloc[-1]),
                )
                hparams_sig = tuple(sorted(hparams.__dict__.items()))

                errors_map: Dict[str, str] = {}
                reused_names: List[str] = []
                progress_bar = st.progress(0.0, text="Starting model training...")
                status_placeholder = st.empty()

                total = len(selected_keys)
                for idx, model_key in enumerate(selected_keys):
                    spec = MODEL_BY_KEY[model_key]
                    full_sig = (data_sig, hparams_sig, model_key, bool(save_artifacts))
                    if (
                        not force_retrain
                        and model_key in trained_map
                        and sig_map.get(model_key) == full_sig
                    ):
                        reused_names.append(spec.display_name)
                        progress_bar.progress(
                            (idx + 1) / total,
                            text=f"Reused cached {spec.display_name} ({idx + 1}/{total})",
                        )
                        continue

                    status_placeholder.info(
                        f"Training **{spec.display_name}** ({idx + 1}/{total})..."
                    )
                    try:
                        res = train_single_model(
                            model_key=model_key,
                            prepared=prepared,
                            hparams=hparams,
                            save_dir=models_dir if save_artifacts else None,
                        )
                        trained_map[model_key] = res
                        sig_map[model_key] = full_sig
                    except Exception as exc:
                        errors_map[spec.display_name] = str(exc)

                    progress_bar.progress(
                        (idx + 1) / total,
                        text=f"Completed {idx + 1}/{total}: {spec.display_name}",
                    )

                st.session_state["trained_models"] = trained_map
                st.session_state["trained_model_signatures"] = sig_map
                st.session_state["training_errors"] = errors_map
                if reused_names:
                    st.session_state["training_reuse_notice"] = (
                        f"Avoided unnecessary re-training for unchanged model(s): {', '.join(reused_names)}."
                    )
                else:
                    st.session_state["training_reuse_notice"] = None

                if trained_map:
                    best_key = min(
                        trained_map.keys(),
                        key=lambda k: (
                            trained_map[k].metrics.get("RMSE")
                            if trained_map[k].metrics.get("RMSE") is not None
                            else float("inf")
                        ),
                    )
                    st.session_state["selected_model"] = trained_map[best_key].model_name
                    st.session_state["forecasting_status"] = (
                        f"Trained {len(trained_map)} Model(s)"
                    )
                    st.session_state["last_prediction_status"] = (
                        f"Test predictions generated ({trained_map[best_key].model_name})"
                    )
                status_placeholder.empty()
                st.rerun()

    trained_models: Dict[str, ModelTrainingResult] = (
        st.session_state.get("trained_models") or {}
    )
    training_errors: Dict[str, str] = st.session_state.get("training_errors") or {}
    prepared_data: Optional[PreparedTrainingData] = st.session_state.get(
        "prepared_training_data"
    )

    reuse_notice = st.session_state.get("training_reuse_notice")
    if reuse_notice:
        st.info(reuse_notice)

    for err_model, err_msg in training_errors.items():
        st.error(f"**{err_model} training error:** {err_msg}")

    with right_col:
        if trained_models:
            fig_pred = _build_predictions_comparison_chart(
                trained_models=trained_models,
                target_column=target_col,
            )
            st.plotly_chart(fig_pred, width="stretch", key="training_progress_chart")
        else:
            render_plotly_placeholder(
                title="Actual vs. Predicted Values on Test Split",
                xaxis_title="Timestamp",
                yaxis_title=target_col,
                height=410,
                placeholder_note="Select one or more models on the left and click 'Train Selected Models'",
                key="training_progress_chart",
            )

    if not trained_models:
        render_empty_state(
            icon="📋",
            title="No Models Trained Yet",
            message=(
                "Choose any combination of ARIMA, SVR, Random Forest, XGBoost, LSTM, and GRU, "
                "adjust hyperparameters if needed, and click 'Train Selected Models'."
            ),
        )
    else:
        st.divider()
        st.subheader("Trained Model Metrics (Actual Test Split)")
        rows = []
        for res in trained_models.values():
            rows.append(
                {
                    "Model": res.model_name,
                    "Family": res.model_family,
                    "RMSE": round(res.metrics["RMSE"], 4) if res.metrics["RMSE"] is not None else None,
                    "MAE": round(res.metrics["MAE"], 4) if res.metrics["MAE"] is not None else None,
                    "MAPE (%)": round(res.metrics["MAPE (%)"], 2) if res.metrics["MAPE (%)"] is not None else None,
                    "R²": round(res.metrics["R2"], 4) if res.metrics["R2"] is not None else None,
                    "Train Time (s)": round(res.training_time_seconds, 3),
                    "Saved Artifact": res.artifact_path.name if res.artifact_path else "In-memory",
                }
            )
        metrics_df = pd.DataFrame(rows).sort_values(by="RMSE", na_position="last")
        st.dataframe(metrics_df, width="stretch", hide_index=True)

        rnn_loss_fig = _build_rnn_loss_chart(trained_models)
        if rnn_loss_fig is not None:
            st.plotly_chart(rnn_loss_fig, width="stretch", key="mt_rnn_loss_chart")

        with st.expander("Input Preparation & Model Training Notes", expanded=False):
            if prepared_data is not None:
                for note in prepared_data.preparation_notes:
                    st.write(f"- {note}")
            for res in trained_models.values():
                for note in res.notes:
                    st.write(f"- **{res.model_name}:** {note}")

    st.divider()
    st.subheader("Reuse Saved Models for Predictions")
    saved_artifacts = list_saved_model_artifacts(models_dir)
    if not saved_artifacts:
        st.info("No saved model files found in `models/` yet. Train models with saving enabled to reuse them here.")
        return

    artifact_map = {
        f"{item['model_name']} ({item['filename']})": item for item in saved_artifacts
    }
    rc1, rc2 = st.columns([2, 1])
    with rc1:
        chosen_artifact_label = st.selectbox(
            "Saved Model Artifact",
            options=list(artifact_map.keys()),
            key="mt_saved_artifact_select",
        )
    with rc2:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        reuse_clicked = st.button(
            "Predict with Saved Model",
            width="stretch",
            key="mt_reuse_predict_btn",
        )

    if reuse_clicked:
        chosen_info = artifact_map[chosen_artifact_label]
        try:
            with st.spinner(f"Predicting with saved {chosen_info['model_name']} model..."):
                prep_for_pred = prepared_data or prepare_model_inputs(
                    active_df=active_df,
                    date_column=date_col,
                    target_column=target_col,
                    preprocessed_df=preprocessed_df,
                    preprocessing_result=prep_result,
                    fe_result=fe_result,
                    train_ratio=train_pct / 100.0,
                )
                st.session_state["prepared_training_data"] = prep_for_pred

                if chosen_info["model_key"] == "arima":
                    preds = predict_with_saved_model(
                        artifact_path=chosen_info["path"],
                        steps=len(prep_for_pred.uni_test_y),
                    )
                    preview_df = pd.DataFrame(
                        {
                            date_col: prep_for_pred.uni_test_timestamps,
                            "Actual": prep_for_pred.uni_test_y,
                            f"{chosen_info['model_name']} Saved Prediction": preds,
                        }
                    )
                else:
                    preds = predict_with_saved_model(
                        artifact_path=chosen_info["path"],
                        X_input=prep_for_pred.X_test,
                        X_history=prep_for_pred.X_train,
                    )
                    preview_df = pd.DataFrame(
                        {
                            date_col: prep_for_pred.ml_test_timestamps,
                            "Actual": prep_for_pred.y_test,
                            f"{chosen_info['model_name']} Saved Prediction": preds,
                        }
                    )
            st.session_state["saved_prediction_preview"] = {
                "model_name": chosen_info["model_name"],
                "df": preview_df,
            }
            st.session_state["last_prediction_status"] = (
                f"Reused saved {chosen_info['model_name']}"
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Saved model prediction failed: {exc}")

    saved_preview = st.session_state.get("saved_prediction_preview")
    if saved_preview is not None:
        st.success(
            f"Generated {len(saved_preview['df']):,} predictions from saved "
            f"**{saved_preview['model_name']}** artifact."
        )
        st.dataframe(saved_preview["df"], width="stretch", height=260)


def render_model_comparison(base_dir: Optional[Path] = None) -> None:
    """Render the fair Train/Val/Test Model Evaluation & Model Comparison page."""
    from backend.model_evaluator import (
        EVALUATION_METRICS,
        EvaluationSplitConfig,
        ModelComparisonReport,
        evaluate_all_models,
        prepare_evaluation_splits,
        rank_comparison_report,
    )
    from backend.model_trainer import MODEL_BY_KEY, MODEL_CATALOG, TrainingHyperparameters
    from frontend.comparison_charts import (
        build_individual_actual_vs_predicted_chart,
        build_mae_rmse_training_time_chart,
        build_metric_comparison_chart,
    )

    resolved_base_dir = base_dir or Path(__file__).resolve().parents[2]
    models_dir = resolved_base_dir / "models"

    render_page_header(
        icon="⚖️",
        title="Model Comparison",
        subtitle="Evaluate all six forecasting models on identical chronological Train / Validation / Test splits.",
        badge_text="Step 6 • Fair Evaluation",
    )
    render_active_dataset_banner()

    active_df: Optional[pd.DataFrame] = st.session_state.get("active_dataset_df")
    preprocessed_df: Optional[pd.DataFrame] = st.session_state.get("preprocessed_df")
    fe_result: Optional[FeatureEngineeringResult] = st.session_state.get("feature_engineering_result")
    date_col: Optional[str] = st.session_state.get("selected_date_col")
    target_col: Optional[str] = st.session_state.get("selected_target_col")
    val_report = st.session_state.get("dataset_validation_report")

    if (active_df is None and preprocessed_df is None) or not date_col or not target_col:
        render_empty_state(
            icon="⚖️",
            title="Dataset Required for Model Comparison",
            message=(
                "Upload or load a dataset on Dataset Upload before running fair multi-model "
                "evaluation and comparison."
            ),
            next_step="Go to Dataset Upload to select your CSV, date column, and target column",
        )
        return

    if val_report is not None and not val_report.is_valid:
        st.error(
            "Active dataset failed validation on Dataset Upload. Fix date/target column selections "
            "before evaluating models."
        )
        return

    key_to_label = {spec.key: f"{spec.display_name} ({spec.library})" for spec in MODEL_CATALOG}
    label_to_key = {label: key for key, label in key_to_label.items()}
    all_labels = list(key_to_label.values())
    comp_cfg = st.session_state.setdefault("comparison_settings", {})
    default_comp_labels = [
        lbl for lbl in (comp_cfg.get("selected_labels") or all_labels) if lbl in all_labels
    ] or all_labels
    metric_default = comp_cfg.get("metric", "RMSE")

    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.2, 1.0, 1.0, 1.2])
    with ctrl_col1:
        selected_metric = st.selectbox(
            "Evaluation Metric (For Ranking)",
            options=list(EVALUATION_METRICS),
            index=list(EVALUATION_METRICS).index(metric_default) if metric_default in EVALUATION_METRICS else 0,
            key="comparison_metric_select",
        )
    with ctrl_col2:
        train_pct = st.slider(
            "Train Split (%)",
            min_value=50,
            max_value=80,
            value=int(comp_cfg.get("train_pct", 70)),
            step=5,
            key="mc_train_pct",
        )
    with ctrl_col3:
        max_val_pct = min(30, 90 - train_pct)
        val_pct = st.slider(
            "Validation Split (%)",
            min_value=10,
            max_value=max_val_pct,
            value=min(int(comp_cfg.get("val_pct", 15)), max_val_pct),
            step=5,
            key="mc_val_pct",
        )
    with ctrl_col4:
        test_pct = 100 - train_pct - val_pct
        st.metric("Held-Out Test Split", f"{test_pct}%")

    opt_col1, opt_col2, opt_col3 = st.columns([2.2, 0.9, 0.9])
    with opt_col1:
        chosen_labels = st.multiselect(
            "Models to Evaluate",
            options=all_labels,
            default=default_comp_labels,
            key="mc_models_select",
        )
        chosen_keys = [label_to_key[lbl] for lbl in chosen_labels]
    with opt_col2:
        rnn_epochs = int(
            st.number_input(
                "LSTM / GRU Epochs",
                min_value=2,
                max_value=150,
                value=int(comp_cfg.get("rnn_epochs", 20)),
                step=5,
                key="mc_rnn_epochs",
            )
        )
    with opt_col3:
        random_seed = int(
            st.number_input(
                "Random Seed",
                min_value=0,
                max_value=99999,
                value=int(comp_cfg.get("random_seed", 42)),
                key="mc_random_seed",
            )
        )

    force_reeval = st.checkbox(
        "Force re-evaluation if configuration is unchanged",
        value=False,
        key="mc_force_reeval_chk",
    )
    comp_cfg.update(
        {
            "metric": selected_metric,
            "train_pct": int(train_pct),
            "val_pct": int(val_pct),
            "selected_labels": list(chosen_labels),
            "rnn_epochs": int(rnn_epochs),
            "random_seed": int(random_seed),
        }
    )

    b1, b2, _ = st.columns([1.2, 1.0, 2.0])
    with b1:
        run_eval_clicked = st.button(
            "Run Fair Evaluation",
            disabled=len(chosen_keys) == 0,
            width="stretch",
            key="mc_run_evaluation_btn",
        )
    with b2:
        clear_eval_clicked = st.button(
            "Clear Comparison",
            disabled=st.session_state.get("model_comparison_report") is None,
            width="stretch",
            key="mc_clear_btn",
        )

    if clear_eval_clicked:
        st.session_state["model_comparison_report"] = None
        st.session_state["comparison_signature"] = None
        st.session_state["comparison_error"] = None
        st.rerun()

    if run_eval_clicked:
        st.session_state["comparison_error"] = None
        eval_sig = (
            st.session_state.get("active_dataset_source_id"),
            date_col,
            target_col,
            preprocessed_df is not None,
            tuple(fe_result.feature_names) if fe_result is not None else (),
            int(train_pct),
            int(val_pct),
            tuple(chosen_keys),
            int(rnn_epochs),
            int(random_seed),
        )
        existing_report = st.session_state.get("model_comparison_report")
        if (
            not force_reeval
            and existing_report is not None
            and st.session_state.get("comparison_signature") == eval_sig
        ):
            st.info("Comparison results for this exact configuration are already up to date (skipped redundant re-training).")
        else:
            try:
                split_cfg = EvaluationSplitConfig(
                    train_ratio=train_pct / 100.0,
                    val_ratio=val_pct / 100.0,
                )
                with st.spinner("Preparing chronological Train / Validation / Test splits..."):
                    splits = prepare_evaluation_splits(
                        active_df=active_df,
                        date_column=date_col,
                        target_column=target_col,
                        split_config=split_cfg,
                        preprocessed_df=preprocessed_df,
                        fe_result=fe_result,
                    )

                progress_bar = st.progress(0.0, text="Preparing chronological evaluation splits...")
                status_box = st.empty()

                def _on_progress(done: int, total: int, label: str) -> None:
                    frac = done / max(1, total)
                    if done < total:
                        status_box.info(f"Evaluating **{label}** ({done + 1}/{total}) on shared test period...")
                        progress_bar.progress(frac, text=f"Evaluating {label} ({done + 1}/{total})...")
                    else:
                        progress_bar.progress(1.0, text="Evaluation complete.")

                hparams = TrainingHyperparameters(
                    random_state=random_seed,
                    rnn_epochs=rnn_epochs,
                )
                report = evaluate_all_models(
                    splits=splits,
                    hparams=hparams,
                    model_keys=chosen_keys,
                    selected_metric=selected_metric,
                    save_dir=models_dir,
                    progress_callback=_on_progress,
                )
                status_box.empty()
                st.session_state["model_comparison_report"] = report
                st.session_state["comparison_signature"] = eval_sig

                evaluated_cnt = sum(1 for e in report.entries if e.status == "Evaluated")
                if report.best_model_name:
                    st.session_state["selected_model"] = report.best_model_name
                    st.session_state["forecasting_status"] = f"Evaluated {evaluated_cnt} Model(s)"
                    st.session_state["last_prediction_status"] = (
                        f"Best ({report.selected_metric}): {report.best_model_name}"
                    )
                st.rerun()
            except Exception as exc:
                st.session_state["comparison_error"] = str(exc)

    comp_error = st.session_state.get("comparison_error")
    if comp_error:
        st.error(f"Model evaluation error: {comp_error}")

    report: Optional[ModelComparisonReport] = st.session_state.get("model_comparison_report")
    if report is None:
        render_plotly_placeholder(
            title="Model Performance Benchmark",
            xaxis_title="Model",
            yaxis_title=selected_metric,
            height=350,
            placeholder_note="Click 'Run Fair Evaluation' above to evaluate all models on an identical test period",
            key="comparison_bar_chart",
        )
        render_empty_state(
            icon="📊",
            title="No Model Comparison Results Yet",
            message=(
                "Run evaluation above to compute actual MAE, RMSE, MAPE, and training time "
                "across identical chronological Train / Validation / Test splits."
            ),
        )
        return

    # Re-rank dynamically if the user switched the evaluation metric dropdown
    if report.selected_metric != selected_metric:
        report = rank_comparison_report(report, selected_metric=selected_metric)
        st.session_state["model_comparison_report"] = report

    evaluated_entries = [e for e in report.entries if e.status == "Evaluated"]
    failed_entries = [e for e in report.entries if e.status == "Failed"]

    # Winner Banner + Summary Metrics
    if report.best_model_name and report.best_metric_value is not None:
        unit = "%" if report.selected_metric == "MAPE (%)" else ""
        st.success(
            f"**Best-Performing Model ({report.selected_metric}):** "
            f"**{report.best_model_name}** — {report.selected_metric} = "
            f"**{report.best_metric_value:,.4f}{unit}**"
        )
    elif evaluated_entries:
        st.info(
            f"Evaluated {len(evaluated_entries)} model(s). `{report.selected_metric}` is undefined "
            "for zero-valued actuals; switch to MAE or RMSE to rank models."
        )
    else:
        st.error("All selected models failed to evaluate. Inspect the failure details below.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Model", report.best_model_name or "N/A")
    k2.metric(
        f"Best {report.selected_metric}",
        (
            f"{report.best_metric_value:,.4f}"
            if report.best_metric_value is not None
            else "N/A"
        ),
    )
    k3.metric(
        "Shared Test Observations",
        f"{report.test_row_count:,}",
        f"Train: {report.train_row_count:,} • Val: {report.val_row_count:,}",
    )
    k4.metric(
        "Evaluated / Failed",
        f"{len(evaluated_entries)} / {len(failed_entries)}",
        f"{report.common_test_start.strftime('%Y-%m-%d')} → {report.common_test_end.strftime('%Y-%m-%d')}",
    )

    for fail in failed_entries:
        st.error(f"**{fail.model_name} failed:** {fail.error_message}")

    st.subheader("Model Comparison Leaderboard")
    st.dataframe(report.comparison_df, width="stretch", hide_index=True)

    if evaluated_entries:
        st.plotly_chart(
            build_metric_comparison_chart(report),
            width="stretch",
            key="comparison_bar_chart",
        )
        st.plotly_chart(
            build_mae_rmse_training_time_chart(report),
            width="stretch",
            key="comparison_multi_metric_chart",
        )

        st.subheader("Actual vs. Predicted Comparison by Model")
        for idx in range(0, len(evaluated_entries), 2):
            pair = evaluated_entries[idx : idx + 2]
            cols = st.columns(len(pair))
            for col, entry in zip(cols, pair):
                with col:
                    fig_ind = build_individual_actual_vs_predicted_chart(
                        entry=entry,
                        target_column=report.target_column,
                        is_best=(entry.model_key == report.best_model_key),
                    )
                    st.plotly_chart(
                        fig_ind,
                        width="stretch",
                        key=f"mc_actual_pred_{entry.model_key}",
                    )

    st.divider()
    st.subheader("Comparison Results Summary")
    st.markdown(report.explanation)
    with st.expander("Chronological Evaluation Split & Fairness Notes", expanded=False):
        for note in report.notes:
            st.write(f"- {note}")


def _build_future_forecast_chart(
    result: "FutureForecastResult",
    history_tail_points: int = 120,
) -> go.Figure:
    """Plot historical actuals alongside future predictions with clear visual separation."""
    hist_ts = result.historical_timestamps.iloc[-history_tail_points:]
    hist_vals = result.historical_values[-history_tail_points:]

    fig = go.Figure()

    # Historical observed trace
    fig.add_trace(
        go.Scatter(
            x=hist_ts,
            y=hist_vals,
            mode="lines",
            name="Historical Actuals",
            line=dict(color="#0F172A", width=2.2),
        )
    )

    # Optional confidence / uncertainty band
    if result.lower_bounds is not None and result.upper_bounds is not None:
        fig.add_trace(
            go.Scatter(
                x=result.future_timestamps,
                y=result.upper_bounds,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=result.future_timestamps,
                y=result.lower_bounds,
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(5, 150, 105, 0.16)",
                name=result.interval_label,
            )
        )

    # Connect last historical point visually to first forecast step with a dashed forecast line
    bridge_x = pd.concat(
        [pd.Series([hist_ts.iloc[-1]]), result.future_timestamps],
        ignore_index=True,
    )
    bridge_y = [float(hist_vals[-1])] + [float(v) for v in result.forecast_values]

    fig.add_trace(
        go.Scatter(
            x=bridge_x,
            y=bridge_y,
            mode="lines+markers",
            name=f"Future Forecast ({result.model_name})",
            line=dict(color="#059669", width=2.4, dash="dash"),
            marker=dict(size=5, color="#059669"),
        )
    )

    forecast_origin = pd.Timestamp(hist_ts.iloc[-1]).isoformat()
    forecast_end = pd.Timestamp(result.future_timestamps.iloc[-1]).isoformat()

    fig.add_vrect(
        x0=forecast_origin,
        x1=forecast_end,
        fillcolor="rgba(5, 150, 105, 0.05)",
        line_width=0,
    )
    fig.add_vline(
        x=forecast_origin,
        line_dash="dot",
        line_color="#059669",
    )
    fig.add_annotation(
        x=forecast_origin,
        y=1.02,
        yref="paper",
        text="Forecast Horizon Start",
        showarrow=False,
        font=dict(size=11, color="#059669"),
        bgcolor="#ECFDF5",
        bordercolor="#059669",
        borderwidth=1,
    )

    fig.update_layout(
        title=f"Historical Values vs. {result.horizon}-Step Future Forecast ({result.model_name})",
        template="plotly_white",
        height=430,
        margin=dict(l=40, r=24, t=58, b=40),
        xaxis_title=result.date_column,
        yaxis_title=result.target_column,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
    )
    return fig


def render_future_forecasting(base_dir: Optional[Path] = None) -> None:
    """Render the Future Forecasting page using trained models across all 6 architectures."""
    from backend.forecaster import (
        FREQUENCY_CHOICES,
        collect_available_trained_models,
        detect_forecast_frequency,
        generate_future_forecast,
        get_recommended_horizons,
    )
    from backend.preprocessing import PreprocessingConfig, run_preprocessing_pipeline

    resolved_base_dir = base_dir or Path(__file__).resolve().parents[2]
    models_dir = resolved_base_dir / "models"

    render_page_header(
        icon="🔮",
        title="Future Forecasting",
        subtitle="Select a trained model, configure forecast horizon and cadence, and generate future estimates.",
        badge_text="Step 7 • Future Forecast",
    )
    render_active_dataset_banner()

    active_df: Optional[pd.DataFrame] = st.session_state.get("active_dataset_df")
    preprocessed_df: Optional[pd.DataFrame] = st.session_state.get("preprocessed_df")
    fe_result: Optional[FeatureEngineeringResult] = st.session_state.get("feature_engineering_result")
    date_col: Optional[str] = st.session_state.get("selected_date_col")
    target_col: Optional[str] = st.session_state.get("selected_target_col")

    if (active_df is None and preprocessed_df is None) or not date_col or not target_col:
        render_empty_state(
            icon="🔮",
            title="Dataset Required for Future Forecasting",
            message="Load a dataset on Dataset Upload and train at least one model before generating future forecasts.",
            next_step="Go to Dataset Upload to select your CSV, date column, and target column",
        )
        return

    session_trained = st.session_state.get("trained_models") or {}
    comp_report = st.session_state.get("model_comparison_report")
    has_session_trained = bool(session_trained) or (
        comp_report is not None
        and any(getattr(e, "status", None) == "Evaluated" for e in getattr(comp_report, "entries", []))
    )

    if not has_session_trained:
        render_empty_state(
            icon="🤖",
            title="Train a Model Before Forecasting",
            message=(
                "No models have been trained on the active dataset yet. "
                "Please train or evaluate at least one model on Model Training or Model Comparison "
                "before generating future forecasts."
            ),
            next_step="Go to Model Training or Model Comparison to train your forecasting models",
        )
        return

    # Collect only models trained/evaluated in the active dataset workflow
    candidates = [
        c
        for c in collect_available_trained_models(
            models_dir=models_dir,
            trained_models=session_trained,
            comparison_report=comp_report,
        )
        if c.source_label in ("Model Training", "Model Comparison")
    ]
    if not candidates:
        render_empty_state(
            icon="🤖",
            title="No Trained Models Available",
            message="Train at least one model with saving enabled before generating future forecasts.",
            next_step="Go to Model Training or Model Comparison and train a model",
        )
        return

    # Prepare clean historical DataFrame if preprocessing hasn't been run explicitly yet
    if preprocessed_df is not None:
        hist_df = preprocessed_df.copy(deep=True)
    else:
        try:
            prep_auto = run_preprocessing_pipeline(
                raw_df=active_df,  # type: ignore[arg-type]
                date_column=date_col,
                target_column=target_col,
                config=PreprocessingConfig(),
            )
            hist_df = prep_auto.after_df
        except Exception as exc:
            st.error(f"Could not prepare historical dataset for forecasting: {exc}")
            return

    detected_freq, _ = detect_forecast_frequency(hist_df[date_col])
    recommended_horizons = get_recommended_horizons(detected_freq)

    cand_by_label = {
        f"{c.model_name} ({c.source_label})": c for c in candidates
    }
    labels = list(cand_by_label.keys())
    current_best = st.session_state.get("selected_model")
    default_idx = next(
        (i for i, lbl in enumerate(labels) if cand_by_label[lbl].model_name == current_best),
        0,
    )

    cfg_col, chart_col = st.columns([1.05, 1.95])
    with cfg_col:
        st.subheader("Forecast Configuration")
        selected_label = st.selectbox(
            "Trained Forecasting Model",
            options=labels,
            index=default_idx,
            key="ff_model_selector",
        )
        selected_candidate = cand_by_label[selected_label]

        freq_choice = st.selectbox(
            f"Forecast Frequency (Detected: {detected_freq})",
            options=list(FREQUENCY_CHOICES),
            index=0,
            key="forecast_horizon_unit",
        )

        horizon_mode = st.radio(
            "Horizon Selection Mode",
            options=["Preset Steps", "Custom Steps"],
            horizontal=True,
            key="ff_horizon_mode",
        )
        if horizon_mode == "Preset Steps":
            horizon_steps = int(
                st.selectbox(
                    f"Forecast Horizon ({detected_freq} presets)",
                    options=recommended_horizons,
                    index=min(1, len(recommended_horizons) - 1),
                    key="ff_preset_horizon",
                )
            )
        else:
            horizon_steps = int(
                st.number_input(
                    "Forecast Horizon (Steps)",
                    min_value=1,
                    max_value=365,
                    value=recommended_horizons[0],
                    step=1,
                    key="forecast_horizon_steps",
                )
            )

        include_intervals = st.checkbox(
            "Show Uncertainty / Confidence Intervals",
            value=True,
            key="forecast_ci_toggle",
        )
        history_tail = st.slider(
            "Historical Context Shown on Chart",
            min_value=20,
            max_value=max(20, min(500, len(hist_df))),
            value=min(120, len(hist_df)),
            step=10,
            key="ff_history_tail",
        )

        b1, b2 = st.columns(2)
        with b1:
            gen_clicked = st.button(
                "Generate Future Forecast",
                width="stretch",
                key="generate_forecast_btn",
            )
        with b2:
            clear_clicked = st.button(
                "Clear Forecast",
                disabled=st.session_state.get("future_forecast_result") is None,
                width="stretch",
                key="ff_clear_btn",
            )

        if clear_clicked:
            st.session_state["future_forecast_result"] = None
            st.session_state["future_forecast_error"] = None
            st.rerun()

        if gen_clicked:
            st.session_state["future_forecast_error"] = None
            try:
                with st.spinner(
                    f"Generating {horizon_steps}-step future forecast with {selected_candidate.model_name}..."
                ):
                    ff_res = generate_future_forecast(
                        candidate=selected_candidate,
                        historical_df=hist_df,
                        date_column=date_col,
                        target_column=target_col,
                        horizon=horizon_steps,
                        frequency_choice=freq_choice,
                        include_intervals=include_intervals,
                        fe_result=fe_result,
                    )
                st.session_state["future_forecast_result"] = ff_res
                st.session_state["selected_model"] = ff_res.model_name
                st.session_state["forecasting_status"] = f"Forecast Generated ({ff_res.horizon} steps)"
                st.session_state["last_prediction_status"] = (
                    f"{ff_res.model_name} ({ff_res.horizon} {ff_res.used_frequency} steps)"
                )
                st.rerun()
            except Exception as exc:
                st.session_state["future_forecast_error"] = str(exc)

    ff_error = st.session_state.get("future_forecast_error")
    if ff_error:
        st.error(f"Forecast generation error: {ff_error}")

    ff_result: Optional[FutureForecastResult] = st.session_state.get("future_forecast_result")

    with chart_col:
        if ff_result is not None:
            st.plotly_chart(
                _build_future_forecast_chart(ff_result, history_tail_points=int(history_tail)),
                width="stretch",
                key="future_forecast_chart",
            )
        else:
            render_plotly_placeholder(
                title="Historical Values & Future Forecast Horizon",
                xaxis_title=date_col,
                yaxis_title=target_col,
                height=430,
                placeholder_note="Select a trained model and horizon on the left, then click 'Generate Future Forecast'",
                key="future_forecast_chart",
            )

    if ff_result is None:
        render_empty_state(
            icon="📋",
            title="No Future Forecast Generated Yet",
            message=(
                "Choose a trained model, verify the forecast frequency and horizon, "
                "and click 'Generate Future Forecast' to view future predictions and download CSV results."
            ),
        )
        return

    st.divider()
    st.subheader(f"Selected Model & Held-Out Test Performance — {ff_result.model_name}")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Selected Model", ff_result.model_name)
    m2.metric("Forecast Horizon", f"{ff_result.horizon} ({ff_result.used_frequency})")
    metrics = ff_result.held_out_metrics or {}
    m3.metric("Test MAE", f"{metrics['MAE']:,.4f}" if metrics.get("MAE") is not None else "N/A")
    m4.metric("Test RMSE", f"{metrics['RMSE']:,.4f}" if metrics.get("RMSE") is not None else "N/A")
    m5.metric(
        "Test MAPE",
        f"{metrics['MAPE (%)']:,.2f}%" if metrics.get("MAPE (%)") is not None else "N/A",
    )

    st.info(
        "**Forecast Disclaimer:** Future predictions are statistical and machine learning estimates "
        "computed from historical patterns and model assumptions. Real-world future outcomes may "
        "differ due to unforeseen shocks, structural changes, or external events."
    )

    st.subheader("Future Forecast Output Table")
    st.dataframe(ff_result.forecast_df, width="stretch", hide_index=True, height=320)

    csv_bytes = ff_result.forecast_df.to_csv(index=False).encode("utf-8")
    safe_model_slug = ff_result.model_key.lower().replace(" ", "_")
    st.download_button(
        label="Download Future Forecast as CSV",
        data=csv_bytes,
        file_name=f"future_forecast_{safe_model_slug}_{ff_result.horizon}_steps.csv",
        mime="text/csv",
        key="ff_download_csv_btn",
    )

    with st.expander("Forecasting Procedure & Technical Notes", expanded=False):
        st.write(f"- **Detected Dataset Frequency:** {ff_result.detected_frequency}")
        st.write(f"- **Applied Timestamp Cadence:** {ff_result.used_frequency}")
        st.write(f"- **Interval Method:** {ff_result.interval_label}")
        for note in ff_result.notes:
            st.write(f"- {note}")


def render_reports(base_dir: Path) -> None:
    """Render the Reports section wired to real session outputs and results/ export."""
    from backend.report_generator import (
        REPORT_FORMATS,
        REPORT_SECTIONS,
        build_report_payload,
        list_saved_reports,
        render_report_bytes,
        save_report_artifact,
    )

    results_dir = base_dir / "results"
    render_page_header(
        icon="📑",
        title="Reports",
        subtitle="Compile and export experiment summaries, model metrics, and future forecasts from actual results.",
        badge_text="Step 8 • Export & Summary",
    )
    render_active_dataset_banner()

    active_meta = st.session_state.get("active_dataset_meta")
    date_col = st.session_state.get("selected_date_col")
    target_col = st.session_state.get("selected_target_col")
    val_report = st.session_state.get("dataset_validation_report")
    prep_result = st.session_state.get("preprocessing_result")
    eda_report = st.session_state.get("eda_report_cache")
    trained_models = st.session_state.get("trained_models") or {}
    comp_report = st.session_state.get("model_comparison_report")
    ff_result = st.session_state.get("future_forecast_result")

    availability = {
        "Dataset Summary": active_meta is not None,
        "Preprocessing Log": prep_result is not None,
        "EDA Diagnostics": eda_report is not None,
        "Model Comparison Metrics": comp_report is not None or bool(trained_models),
        "Future Forecast Table": ff_result is not None,
    }

    col1, col2 = st.columns([1.05, 1.95])
    with col1:
        st.subheader("Report Builder")
        st.caption("Available Pipeline Sections")
        for sec_name, ready in availability.items():
            icon_txt = "✅" if ready else "⏳"
            st.text(f"{icon_txt} {sec_name}")

        default_sections = [s for s, ready in availability.items() if ready] or ["Dataset Summary"]
        selected_sections = st.multiselect(
            "Sections to Include",
            options=list(REPORT_SECTIONS),
            default=default_sections,
            key="report_sections",
        )
        export_format = st.selectbox(
            "Export Format",
            options=list(REPORT_FORMATS),
            key="report_format",
        )
        save_to_disk = st.checkbox(
            "Save generated report to `results/`",
            value=True,
            key="report_save_disk_chk",
        )

        generate_clicked = st.button(
            "Generate Report",
            disabled=not any(availability.values()) or len(selected_sections) == 0,
            width="stretch",
            key="export_report_btn",
        )

        if generate_clicked:
            try:
                with st.spinner("Generating report from workflow outputs..."):
                    payload = build_report_payload(
                        sections=selected_sections,
                        active_meta=active_meta,
                        date_col=date_col,
                        target_col=target_col,
                        validation_report=val_report,
                        prep_result=prep_result,
                        eda_report=eda_report,
                        trained_models=trained_models,
                        comparison_report=comp_report,
                        forecast_result=ff_result,
                    )
                    data_bytes, filename, mime_type = render_report_bytes(
                        payload=payload,
                        export_format=export_format,
                    )
                    saved_path = (
                        save_report_artifact(results_dir, data_bytes, filename)
                        if save_to_disk
                        else None
                    )
                st.session_state["last_report_artifact"] = {
                    "filename": filename,
                    "mime_type": mime_type,
                    "bytes": data_bytes,
                    "format": export_format,
                    "sections": list(payload["sections"].keys()),
                    "saved_path": str(saved_path) if saved_path else None,
                }
                st.success(f"Generated report: `{filename}`")
            except Exception as exc:
                st.error(f"Report generation failed: {exc}")

    with col2:
        st.subheader("Generated Report Preview & Download")
        last_rep = st.session_state.get("last_report_artifact")
        if last_rep is not None:
            st.info(
                f"**Latest Report:** `{last_rep['filename']}` ({last_rep['format']}) | "
                f"**Sections:** {', '.join(last_rep['sections'])}"
            )
            st.download_button(
                label=f"Download {last_rep['filename']}",
                data=last_rep["bytes"],
                file_name=last_rep["filename"],
                mime=last_rep["mime_type"],
                key="report_download_latest_btn",
            )
            if last_rep["format"] in ("JSON", "Markdown Summary", "CSV"):
                preview_text = last_rep["bytes"].decode("utf-8", errors="replace")
                st.code(preview_text[:4000], language="json" if last_rep["format"] == "JSON" else "markdown")
        else:
            render_empty_state(
                icon="📄",
                title="No Report Generated in This Session",
                message="Select completed pipeline sections on the left and click 'Generate Report' to export real summaries and forecasts.",
            )

        st.divider()
        st.subheader("Saved Artifacts (`results/`)")
        saved_reports = list_saved_reports(results_dir)
        if saved_reports:
            saved_df = pd.DataFrame(
                [
                    {"Filename": item["filename"], "Size (KB)": item["size_kb"]}
                    for item in saved_reports
                ]
            )
            st.dataframe(saved_df, width="stretch", hide_index=True)
        else:
            st.info("No saved report files in `results/` yet.")
