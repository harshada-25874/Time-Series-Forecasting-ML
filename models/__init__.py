"""Forecasting models package exposing all six forecasting architectures."""

from models.arima_model import is_pmdarima_available, predict_arima, train_arima_model
from models.base import ModelTrainingResult, compute_forecast_metrics
from models.gru_model import predict_gru, train_gru_model
from models.lstm_model import predict_lstm, train_lstm_model
from models.random_forest_model import predict_random_forest, train_random_forest_model
from models.svr_model import SUPPORTED_KERNELS, predict_svr, train_svr_model
from models.xgboost_model import predict_xgboost, train_xgboost_model

__all__ = [
    "ModelTrainingResult",
    "SUPPORTED_KERNELS",
    "compute_forecast_metrics",
    "is_pmdarima_available",
    "predict_arima",
    "predict_gru",
    "predict_lstm",
    "predict_random_forest",
    "predict_svr",
    "predict_xgboost",
    "train_arima_model",
    "train_gru_model",
    "train_lstm_model",
    "train_random_forest_model",
    "train_svr_model",
    "train_xgboost_model",
]
