"""
Household Power Consumption Forecasting Dashboard
---------------------------------------------------
Supports SES, Holt's (double exponential smoothing), Holt-Winters (triple
exponential smoothing), ARIMA and SARIMA. Self-contained: tries to reuse
your project's src/ modules for data loading if present, otherwise falls
back to auto-discovering a CSV/txt file or letting you upload one.

Run with:
    streamlit run streamlit_app/app.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from statsmodels.tsa.holtwinters import SimpleExpSmoothing, Holt, ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    import plotly.graph_objects as go
    PLOTLY_OK = True
except ImportError:
    PLOTLY_OK = False

st.set_page_config(
    page_title="Household Power Forecasting",
    page_icon="\u26a1",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

TARGET_COL_CANDIDATES = [
    "Global_active_power",
    "global_active_power",
    "Global active power",
    "power",
    "value",
]


def _find_target_column(df: pd.DataFrame) -> str:
    for c in TARGET_COL_CANDIDATES:
        if c in df.columns:
            return c
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        return numeric_cols[0]
    raise ValueError("Could not find a numeric target column in the dataset.")


def _find_data_file() -> Path | None:
    search_dirs = [PROJECT_ROOT / "data", PROJECT_ROOT / "data" / "raw", PROJECT_ROOT]
    patterns = ["*.csv", "*.txt"]
    skip_names = {"requirements.txt", "readme.txt"}
    for d in search_dirs:
        if not d.exists():
            continue
        for pattern in patterns:
            for f in sorted(d.glob(pattern)):
                if f.name.lower() in skip_names:
                    continue
                return f
    return None


@st.cache_data(show_spinner=False)
def load_raw_dataframe(uploaded_bytes: bytes | None, uploaded_name: str | None) -> pd.DataFrame:
    """Load the raw dataset either from an uploaded file or by trying the
    project's own src.data_loader, then falling back to auto-discovery."""

    if uploaded_bytes is not None:
        import io
        sep = ";" if uploaded_name and uploaded_name.endswith(".txt") else None
        return pd.read_csv(io.BytesIO(uploaded_bytes), sep=sep, engine="python", na_values=["?", "NA", ""])

    # 1) Try the project's own loader if it exists
    try:
        from src.data_loader import load_power_consumption_data  # type: ignore
        df = load_power_consumption_data()
        if isinstance(df, pd.Series):
            df = df.to_frame(name="Global_active_power")
        return df
    except Exception:
        pass

    # 2) Auto-discover a CSV/txt in common locations
    found = _find_data_file()
    if found is not None:
        sep = ";" if found.suffix == ".txt" else None
        return pd.read_csv(found, sep=sep, engine="python", na_values=["?", "NA", ""])

    raise FileNotFoundError(
        "No dataset found automatically. Upload a CSV/TXT file in the sidebar."
    )


def _build_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Date" in df.columns and "Time" in df.columns:
        df["datetime"] = pd.to_datetime(
            df["Date"].astype(str) + " " + df["Time"].astype(str),
            dayfirst=True,
            errors="coerce",
        )
    else:
        dt_col = None
        for c in df.columns:
            if "date" in c.lower() or "time" in c.lower():
                dt_col = c
                break
        if dt_col is not None:
            df["datetime"] = pd.to_datetime(df[dt_col], errors="coerce")
        else:
            df["datetime"] = pd.date_range(
                end=pd.Timestamp.now().floor("min"), periods=len(df), freq="min"
            )
    df = df.dropna(subset=["datetime"]).set_index("datetime").sort_index()
    return df


@st.cache_data(show_spinner=False)
def get_hourly_series(uploaded_bytes: bytes | None, uploaded_name: str | None) -> pd.Series:
    df = load_raw_dataframe(uploaded_bytes, uploaded_name)

    # If already indexed by datetime (e.g. src.preprocessing already ran)
    if not isinstance(df.index, pd.DatetimeIndex):
        df = _build_datetime_index(df)

    target_col = _find_target_column(df)
    series = pd.to_numeric(df[target_col], errors="coerce")

    # Resample to hourly mean if data looks sub-hourly, otherwise keep as-is
    inferred = pd.infer_freq(series.index[:1000]) if len(series) > 2 else None
    if inferred is None or inferred not in ("h", "H"):
        series = series.resample("h").mean()

    series = series.interpolate(limit=6).dropna()
    series.name = target_col
    return series


# ---------------------------------------------------------------------------
# Modeling
# ---------------------------------------------------------------------------

MODEL_OPTIONS = [
    "Single Exponential Smoothing (SES)",
    "Holt's Method (Double Exponential Smoothing)",
    "Holt-Winters (Triple Exponential Smoothing)",
    "ARIMA",
    "SARIMA",
]


def train_test_split_series(series: pd.Series, test_size: int):
    train = series.iloc[:-test_size]
    test = series.iloc[-test_size:]
    return train, test


def mae_rmse_mape(y_true: pd.Series, y_pred: np.ndarray):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    nonzero = y_true != 0
    mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100) if nonzero.any() else np.nan
    return mae, rmse, mape


def fit_model(model_name: str, train: pd.Series, params: dict):
    """Fit the chosen model on `train` and return a fitted results object
    that exposes .forecast(steps)."""

    if model_name == MODEL_OPTIONS[0]:  # SES
        fit = SimpleExpSmoothing(train, initialization_method="estimated").fit(
            smoothing_level=params.get("alpha"), optimized=params.get("alpha") is None
        )
        return fit

    if model_name == MODEL_OPTIONS[1]:  # Holt
        fit = Holt(
            train,
            damped_trend=params.get("damped", False),
            initialization_method="estimated",
        ).fit(optimized=True)
        return fit

    if model_name == MODEL_OPTIONS[2]:  # Holt-Winters
        fit = ExponentialSmoothing(
            train,
            trend=params.get("trend", "add"),
            seasonal=params.get("seasonal", "add"),
            seasonal_periods=params.get("seasonal_periods", 24),
            damped_trend=params.get("damped", False),
            initialization_method="estimated",
        ).fit(optimized=True)
        return fit

    if model_name == MODEL_OPTIONS[3]:  # ARIMA
        order = (params.get("p", 2), params.get("d", 1), params.get("q", 2))
        fit = ARIMA(train, order=order).fit()
        return fit

    if model_name == MODEL_OPTIONS[4]:  # SARIMA
        order = (params.get("p", 1), params.get("d", 1), params.get("q", 1))
        seasonal_order = (
            params.get("P", 1),
            params.get("D", 1),
            params.get("Q", 1),
            params.get("s", 24),
        )
        fit = SARIMAX(
            train,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        return fit

    raise ValueError(f"Unknown model: {model_name}")


def forecast_with_ci(model_name: str, fitted, steps: int):
    """Return (point_forecast: np.ndarray, lower: np.ndarray|None, upper: np.ndarray|None)."""
    if model_name in (MODEL_OPTIONS[3], MODEL_OPTIONS[4]):  # ARIMA / SARIMA
        pred = fitted.get_forecast(steps=steps)
        mean = np.asarray(pred.predicted_mean)
        conf = pred.conf_int(alpha=0.2)
        lower = np.asarray(conf.iloc[:, 0])
        upper = np.asarray(conf.iloc[:, 1])
        return mean, lower, upper
    else:
        mean = np.asarray(fitted.forecast(steps))
        return mean, None, None


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------

st.title("Household Power Consumption Forecasting Dashboard")
st.write(
    "Train and compare classical forecasting models "
    "(SES, Holt's, Holt-Winters, ARIMA, SARIMA) on household power consumption."
)

with st.sidebar:
    st.header("Data")
    uploaded_file = st.file_uploader(
        "Upload dataset (CSV/TXT) \u2014 optional, auto-detected otherwise",
        type=["csv", "txt"],
    )
    uploaded_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
    uploaded_name = uploaded_file.name if uploaded_file is not None else None

try:
    full_series = get_hourly_series(uploaded_bytes, uploaded_name)
except Exception as e:
    st.error(f"Could not load data: {e}")
    st.stop()

with st.sidebar:
    st.success(f"Loaded {len(full_series):,} hourly points "
               f"({full_series.index.min()} \u2192 {full_series.index.max()})")

    st.header("Training window")
    max_days = max(7, int(len(full_series) / 24))
    default_days = min(60, max_days)
    window_days = st.slider(
        "Use last N days for training/testing", 7, max_days, default_days, step=1
    )

    st.header("Model")
    model_name = st.selectbox("Choose a model", MODEL_OPTIONS, index=2)

    params = {}
    if model_name == MODEL_OPTIONS[0]:
        auto_alpha = st.checkbox("Auto-optimize alpha", value=True)
        if not auto_alpha:
            params["alpha"] = st.slider("Alpha (smoothing level)", 0.01, 1.0, 0.3)
        else:
            params["alpha"] = None

    elif model_name == MODEL_OPTIONS[1]:
        params["damped"] = st.checkbox("Damped trend", value=False)

    elif model_name == MODEL_OPTIONS[2]:
        params["trend"] = st.selectbox("Trend component", ["add", "mul"], index=0)
        params["seasonal"] = st.selectbox("Seasonal component", ["add", "mul"], index=0)
        params["seasonal_periods"] = st.number_input(
            "Seasonal period (hours)", min_value=2, max_value=168, value=24
        )
        params["damped"] = st.checkbox("Damped trend", value=False)

    elif model_name == MODEL_OPTIONS[3]:
        c1, c2, c3 = st.columns(3)
        params["p"] = c1.number_input("p", 0, 10, 2)
        params["d"] = c2.number_input("d", 0, 2, 1)
        params["q"] = c3.number_input("q", 0, 10, 2)

    elif model_name == MODEL_OPTIONS[4]:
        st.caption("Non-seasonal order")
        c1, c2, c3 = st.columns(3)
        params["p"] = c1.number_input("p", 0, 5, 1)
        params["d"] = c2.number_input("d", 0, 2, 1)
        params["q"] = c3.number_input("q", 0, 5, 1)
        st.caption("Seasonal order")
        c4, c5, c6, c7 = st.columns(4)
        params["P"] = c4.number_input("P", 0, 3, 1)
        params["D"] = c5.number_input("D", 0, 2, 1)
        params["Q"] = c6.number_input("Q", 0, 3, 1)
        params["s"] = c7.number_input("s", 2, 168, 24)

    st.header("Forecast settings")
    forecast_steps = st.slider(
        "Forecast horizon (hours)", min_value=24, max_value=168, value=48, step=24
    )
    test_size = st.slider(
        "Hold-out size for evaluation (hours)", min_value=12, max_value=168, value=48, step=12
    )

# ---------------------------------------------------------------------------
# Prepare working series
# ---------------------------------------------------------------------------

working_series = full_series.iloc[-(window_days * 24):]

if test_size >= len(working_series):
    st.warning("Hold-out size is too large for the selected training window. Reduce it or increase the window.")
    st.stop()

train, test = train_test_split_series(working_series, test_size)

# ---------------------------------------------------------------------------
# Train & evaluate
# ---------------------------------------------------------------------------

st.subheader(f"Model: {model_name}")

col_a, col_b = st.columns([1, 1])
with col_a:
    evaluate_clicked = st.button("Train & evaluate on hold-out", type="primary")
with col_b:
    compare_clicked = st.button("Compare all models on this hold-out")


def run_single_model(name: str, prms: dict):
    fitted = fit_model(name, train, prms)
    if name in (MODEL_OPTIONS[3], MODEL_OPTIONS[4]):
        preds = np.asarray(fitted.get_forecast(steps=len(test)).predicted_mean)
    else:
        preds = np.asarray(fitted.forecast(len(test)))
    mae, rmse, mape = mae_rmse_mape(test, preds)
    return fitted, preds, mae, rmse, mape


if evaluate_clicked:
    with st.spinner(f"Training {model_name} and evaluating on the last {test_size} hours..."):
        try:
            fitted, preds, mae, rmse, mape = run_single_model(model_name, params)
        except Exception as e:
            st.error(f"Training failed: {e}")
            st.stop()

    m1, m2, m3 = st.columns(3)
    m1.metric("MAE", f"{mae:.4f}")
    m2.metric("RMSE", f"{rmse:.4f}")
    m3.metric("MAPE", f"{mape:.2f}%" if not np.isnan(mape) else "n/a")

    if PLOTLY_OK:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=train.index[-200:], y=train.values[-200:], name="Train (tail)", line=dict(color="#888")))
        fig.add_trace(go.Scatter(x=test.index, y=test.values, name="Actual (hold-out)", line=dict(color="#2ca02c")))
        fig.add_trace(go.Scatter(x=test.index, y=preds, name="Predicted (hold-out)", line=dict(color="#d62728", dash="dash")))
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        chart_df = pd.DataFrame({"actual": test.values, "predicted": preds}, index=test.index)
        st.line_chart(chart_df)

if compare_clicked:
    results = []
    default_params_by_model = {
        MODEL_OPTIONS[0]: {"alpha": None},
        MODEL_OPTIONS[1]: {"damped": False},
        MODEL_OPTIONS[2]: {"trend": "add", "seasonal": "add", "seasonal_periods": 24, "damped": False},
        MODEL_OPTIONS[3]: {"p": 2, "d": 1, "q": 2},
        MODEL_OPTIONS[4]: {"p": 1, "d": 1, "q": 1, "P": 1, "D": 1, "Q": 1, "s": 24},
    }
    progress = st.progress(0.0, text="Running models...")
    for i, name in enumerate(MODEL_OPTIONS):
        prms = params if name == model_name else default_params_by_model[name]
        try:
            _, _, mae, rmse, mape = run_single_model(name, prms)
            results.append({"Model": name, "MAE": mae, "RMSE": rmse, "MAPE (%)": mape})
        except Exception as e:
            results.append({"Model": name, "MAE": np.nan, "RMSE": np.nan, "MAPE (%)": np.nan})
        progress.progress((i + 1) / len(MODEL_OPTIONS), text=f"Ran {name}")
    progress.empty()

    comp_df = pd.DataFrame(results).sort_values("RMSE", na_position="last").reset_index(drop=True)
    st.dataframe(comp_df, use_container_width=True)
    best = comp_df.iloc[0]["Model"] if not comp_df["RMSE"].isna().all() else None
    if best:
        st.success(f"Best model on this hold-out (lowest RMSE): **{best}**")

# ---------------------------------------------------------------------------
# Generate future forecast (trained on full working window, no hold-out)
# ---------------------------------------------------------------------------

st.subheader("Generate future forecast")

if st.button("Generate forecast", type="primary"):
    with st.spinner(f"Fitting {model_name} on the full training window and forecasting {forecast_steps}h ahead..."):
        try:
            fitted_full = fit_model(model_name, working_series, params)
            mean, lower, upper = forecast_with_ci(model_name, fitted_full, forecast_steps)
        except Exception as e:
            st.error(f"Forecasting failed: {e}")
            st.stop()

    future_index = pd.date_range(
        start=working_series.index[-1] + pd.Timedelta(hours=1),
        periods=forecast_steps,
        freq="h",
    )
    forecast_df = pd.DataFrame({"forecast": mean}, index=future_index)
    if lower is not None:
        forecast_df["lower"] = lower
        forecast_df["upper"] = upper

    if PLOTLY_OK:
        fig = go.Figure()
        tail = working_series.iloc[-200:]
        fig.add_trace(go.Scatter(x=tail.index, y=tail.values, name="History", line=dict(color="#888")))
        fig.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df["forecast"], name="Forecast", line=dict(color="#1f77b4")))
        if "upper" in forecast_df.columns:
            fig.add_trace(go.Scatter(
                x=list(forecast_df.index) + list(forecast_df.index[::-1]),
                y=list(forecast_df["upper"]) + list(forecast_df["lower"][::-1]),
                fill="toself", fillcolor="rgba(31,119,180,0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="80% interval", showlegend=True,
            ))
        fig.update_layout(height=450, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.line_chart(forecast_df[["forecast"]])

    st.dataframe(forecast_df.head(20), use_container_width=True)
    st.download_button(
        "Download forecast as CSV",
        forecast_df.to_csv().encode("utf-8"),
        file_name=f"forecast_{model_name.split()[0].lower()}.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# Recent historical series
# ---------------------------------------------------------------------------

st.subheader("Recent historical series")
recent = full_series.tail(48)
if PLOTLY_OK:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recent.index, y=recent.values, name=full_series.name))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)
else:
    st.line_chart(recent)