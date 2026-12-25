# Time Series Forecasting Using Machine Learning

An end-to-end, modular **Time Series Forecasting** application built with **Python** and **Streamlit**. The system supports uploading custom CSV datasets (or exploring three built-in sample datasets), leakage-free data preprocessing, interactive exploratory data analysis (EDA), lag/rolling/calendar feature engineering, training and fair chronological comparison of **six statistical, machine learning, and deep learning forecasting models**, multi-horizon future forecasting, and downloadable reports.

---

## Key Features

- **Dataset Upload & Validation:** Upload any CSV dataset without assuming fixed column names, inspect metadata/types, validate date/time and numeric target columns, and detect missing values and duplicate records without modifying the original uploaded DataFrame.
- **Leakage-Safe Data Preprocessing:** Converts timestamps, sorts chronologically, handles duplicate timestamps explicitly, analyzes timestamp cadence & irregular intervals, and fits statistical imputation/outlier bounds strictly on the chronological training split.
- **Interactive Exploratory Data Analysis (EDA):** Frequency-aware seasonality decomposition (`seasonal_decompose`), trend estimation, rolling mean/std envelopes, histograms, outlier box plots, ACF/PACF plots, numerical correlation heatmaps, and data-driven observation summaries.
- **Feature Engineering:** Generates target lags (`lag_1`, `lag_2`, `lag_3`, `lag_7`, etc.), leakage-safe shifted rolling statistics (`shift(1)` before mean/std/min/max), calendar features (`Year`, `Month`, `Day`, `Day of week`, `Quarter`, `Hour`, `Is weekend`), optional lagged numerical predictors, warm-up row handling, and train-only feature scaling.
- **Six Real Forecasting Algorithms:** Separate modular implementations for **ARIMA**, **SVR**, **Random Forest**, **XGBoost**, **LSTM**, and **GRU**, with model persistence and prediction reuse.
- **Fair Model Evaluation & Comparison:** Chronological 3-way **Train / Validation / Test** splits evaluating all models on the exact same held-out test period and target scale with **MAE**, **RMSE**, and zero-safe **MAPE**, plus interactive comparison and per-model Actual vs. Predicted charts.
- **Future Forecasting & Reports:** Recursive ML forecasting, autoregressive 3D sequence forecasting for LSTM/GRU, Statsmodels state extension (`append(..., refit=False)`) with 95% confidence intervals for ARIMA, CSV downloads, and multi-format report exports (`HTML`, `JSON`, `CSV`, `Markdown`).

---

## Project Folder Structure

```text
TimeSeriesForecasting/
├── app.py                                      # Streamlit application entry point
├── requirements.txt                            # Compatible Python dependencies
├── README.md                                   # Complete project documentation
├── .gitignore                                  # Git ignore rules
├── backend/
│   ├── __init__.py
│   ├── dataset_manager.py                      # CSV loader, metadata, and validation
│   ├── preprocessing.py                        # Chronological cleaning & leakage-safe splitting
│   ├── eda.py                                  # Frequency-aware EDA analytics
│   ├── feature_engineering.py                  # Lag, shifted rolling, calendar & scaler prep
│   ├── model_trainer.py                        # Training orchestrator & saved-model loader
│   ├── model_evaluator.py                      # Fair Train/Val/Test comparison engine
│   ├── forecaster.py                           # Multi-horizon future forecasting engine
│   └── report_generator.py                     # HTML/JSON/CSV/Markdown report builder
├── frontend/
│   ├── __init__.py
│   ├── styles.py                               # Theme color palette & responsive CSS
│   ├── state.py                                # Session state & page navigation definitions
│   ├── components.py                           # Header, KPI cards, sidebar & empty states
│   ├── eda_charts.py                           # Plotly & Matplotlib EDA chart builders
│   ├── comparison_charts.py                    # Plotly model comparison chart builders
│   └── pages/
│       ├── __init__.py                         # Page router
│       ├── home.py                             # Home Dashboard
│       ├── data_pages.py                       # Upload, Preprocessing, EDA, Feature Eng.
│       └── modeling_pages.py                   # Training, Comparison, Future Forecast, Reports
├── models/
│   ├── __init__.py
│   ├── base.py                                 # Common ModelTrainingResult, metrics, persistence
│   ├── _rnn_common.py                          # Shared Keras LSTM/GRU sequence helper
│   ├── arima_model.py                          # Statsmodels ARIMA
│   ├── svr_model.py                            # Scikit-learn SVR pipeline
│   ├── random_forest_model.py                  # Scikit-learn RandomForestRegressor
│   ├── xgboost_model.py                        # XGBoost XGBRegressor
│   ├── lstm_model.py                           # TensorFlow/Keras LSTM
│   └── gru_model.py                            # TensorFlow/Keras GRU
├── datasets/
│   ├── daily_sales_forecasting.csv             # Sample: Daily retail sales (731 rows)
│   ├── electricity_consumption_forecasting.csv # Sample: Hourly power consumption (1,440 rows)
│   └── weather_forecasting.csv                 # Sample: Daily weather observations (731 rows)
├── results/                                    # Generated report artifacts
├── tests/
│   └── test_project_suite.py                   # Automated end-to-end verification suite
└── utils/                                      # Utility directory reserved for helpers
```

---

## Installation Instructions

### Prerequisites
- **Python 3.10+** (verified on **Python 3.14.8**)
- `pip` package manager

### Setup Steps

1. **Navigate to the project directory:**
   ```powershell
   cd TimeSeriesForecasting
   ```

2. **Create a Python virtual environment:**
   ```powershell
   python -m venv venv
   ```

3. **Activate the virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - **Windows (Command Prompt):**
     ```cmd
     venv\Scripts\activate.bat
     ```
   - **macOS / Linux:**
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

---

## Execution Instructions

### Run the Streamlit Application

```powershell
streamlit run app.py
```

Or run directly using the virtual environment interpreter:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Once started, open the local URL printed in the terminal (typically `http://localhost:8501`).

### Run the Automated Test Suite

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Sample CSV Datasets

Three built-in datasets are provided in `datasets/` with distinct column schemas and frequencies:

| File | Domain | Cadence | Rows | Date Column | Sample Target Column | Additional Columns |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| `daily_sales_forecasting.csv` | Retail Sales | Daily | 731 | `sale_date` | `daily_revenue` | `store_id`, `units_sold`, `promotion_active` |
| `electricity_consumption_forecasting.csv` | Energy Grid | Hourly | 1,440 | `timestamp` | `consumption_kwh` | `grid_zone`, `peak_demand_kw`, `ambient_temp_c` |
| `weather_forecasting.csv` | Meteorology | Daily | 731 | `observation_date` | `avg_temp_c` | `station`, `humidity_pct`, `wind_speed_kmh`, `precipitation_mm` |

---

## Forecasting Models Documentation

1. **ARIMA (`models/arima_model.py` — Statsmodels):**
   - Classical statistical time-series model (`AR(p)` + differencing `I(d)` + `MA(q)`) trained strictly on the chronological univariate target series `y_train` without forcing tabular ML features.
   - Uses `pmdarima.auto_arima` if installed, or an AIC/Validation-RMSE grid search fallback on training/validation data (`y_train` / `y_val`), plus manual `(p, d, q)` configuration.
   - Extends state up to the forecast origin using `append(..., refit=False)` and produces parametric 95% confidence intervals.

2. **Support Vector Regression (`models/svr_model.py` — Scikit-learn):**
   - Kernel-based regression wrapped inside a `Pipeline([("scaler", StandardScaler()), ("svr", SVR(...))])` so feature standardization is fitted strictly on `X_train`.
   - Supports `rbf`, `linear`, `poly`, and `sigmoid` kernels with configurable `C` and `epsilon`.

3. **Random Forest Regressor (`models/random_forest_model.py` — Scikit-learn):**
   - Bagging ensemble of decision trees trained on lag, shifted-rolling, calendar, and optional lagged numeric predictors.
   - Captures nonlinear interactions robustly with configurable `n_estimators`, `max_depth`, `min_samples_split`, and reproducible `random_state`.

4. **XGBoost Regressor (`models/xgboost_model.py` — XGBoost):**
   - Gradient boosted decision tree regressor optimizing squared error sequentially.
   - Configurable `n_estimators`, `learning_rate`, `max_depth`, `subsample`, and reproducible `random_state`.

5. **LSTM (`models/lstm_model.py` — TensorFlow / Keras):**
   - Long Short-Term Memory recurrent neural network trained on 3D chronological sequence tensors `(samples, lookback, n_features)`.
   - Uses train-only `MinMaxScaler` for inputs and targets, `EarlyStopping` on chronological validation data, and `shuffle=False` during sequence fitting.

6. **GRU (`models/gru_model.py` — TensorFlow / Keras):**
   - Gated Recurrent Unit sequence network sharing the same leakage-safe 3D sequence preparation and train-only scaling pipeline with fewer gating parameters than LSTM.

---

## Evaluation Metrics Explanation

All models are evaluated on the **exact same chronological held-out test period** and original target scale:

- **MAE (Mean Absolute Error):**
  $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$
  Measures average absolute prediction error in the target variable's original units. Less sensitive to extreme spikes.

- **RMSE (Root Mean Squared Error):**
  $$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$
  Penalizes larger prediction errors more heavily than MAE and is expressed in the target's original units.

- **MAPE (Mean Absolute Percentage Error):**
  $$\text{MAPE} = \frac{100\%}{m} \sum_{y_i \neq 0} \left|\frac{y_i - \hat{y}_i}{y_i}\right|$$
  Measures relative percentage error. When the test set contains zero actual values (`|y_i| <= 1e-8`), zero entries are excluded to prevent division by zero, and if all actual values equal zero, MAPE is reported as undefined (`None` / `N/A`).

---

## Instructions for Capturing Project Screenshots (For Demo / Report)

Use a desktop browser at `1440×900` (or `1280×800`) with the sidebar expanded:

1. **Home Dashboard:** Capture initial workspace readiness cards and after completing the full pipeline (`8 / 8` stages completed).
2. **Dataset Upload:** Load `Daily Sales Forecasting`, capture the metadata KPIs, interactive preview table, and green validation summary.
3. **Data Preprocessing:** Run preprocessing with `IQR` outlier detection enabled and capture the before/after Plotly chart (showing the green `Train | Test Split` line) and the 5-card preprocessing summary.
4. **Exploratory Data Analysis:** Capture the **Historical & Trend**, **Distribution & Outliers**, **Seasonality** decomposition, and **Correlation Heatmap** tabs.
5. **Feature Engineering:** Click **Generate Features** and capture the correlation bar chart and `X_train / X_test` shape summary.
6. **Model Training:** Train all 6 models and capture the Actual vs. Predicted overlay chart, metrics table, and LSTM/GRU training loss curve.
7. **Model Comparison:** Run **Fair Evaluation** and capture the Winner banner, Leaderboard table, metric comparison bar charts, and per-model Actual vs. Predicted grid.
8. **Future Forecasting:** Generate a 30-day forecast and capture the Historical vs. Future Forecast chart (with uncertainty band) and CSV download panel.
9. **Reports:** Export an `HTML` or `Markdown` report and capture the report builder & saved artifacts view.

---

## Limitations & Important Notes

- **Forecast Uncertainty:** Predictions are statistical and machine learning estimates derived from historical patterns and do not guarantee future real-world outcomes.
- **Recursive Error Compounding:** Multi-step future forecasts for SVR, Random Forest, XGBoost, LSTM, and GRU feed each predicted step back into subsequent lag/rolling features, so uncertainty typically increases over longer horizons.
- **Exogenous Predictors:** When datasets include extra numerical columns (e.g., `ambient_temp_c` or `promotion_active`), future values beyond the dataset end are held at their last observed historical values unless forecasted separately.
- **Minimum Data Requirements:** Classical seasonal decomposition requires at least `2 × seasonal_period` observations, ACF/PACF requires at least `10` observations, and 3-way Train/Validation/Test evaluation requires at least `20` post-warmup rows.
