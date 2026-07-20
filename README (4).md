# Household Power Consumption — Time Series Forecasting

Time series analysis and forecasting on the **UCI Individual Household Electric Power
Consumption** dataset — minute-level readings from a single household in Sceaux, France
(Dec 2006 – Nov 2010, ~2.07 million rows).

## Files

| File | Description |
|---|---|
| `household_power_timeseries.ipynb` | Full analysis + forecasting notebook (Colab-ready) |
| `model_diagnostics.ipynb` | Separate notebook — deep residual/diagnostic checks for every model |
| `household_power_consumption.txt` | Raw dataset (semicolon-separated, `?` = missing) |
| `README.md` | This file |

## How to run

1. Open `household_power_timeseries.ipynb` in **Google Colab** (File → Upload notebook, or
   drag it into colab.research.google.com).
2. Upload `household_power_consumption.txt` to the Colab session (or mount Google Drive and
   update `FILE_PATH` in the "Environment Setup" section).
3. Run all cells top to bottom (`Runtime → Run all`). Total runtime is roughly 15–30 minutes,
   dominated by the ARIMA/SARIMA grid searches and the RNN/LSTM/GRU training in Sections 9 and 11.

No manual configuration is needed — every package used (`statsmodels`, `scikit-learn`,
`tensorflow`, `pymannkendall`) is either preinstalled on Colab or auto-installed by the notebook.

## What the notebook does

The notebook is organized into 12 sections that mirror the standard time-series-project
workflow, applied to `Global_active_power` (household global active power, kW):

1. **Dataset review** — load, inspect dtypes/shape, numeric conversion, date range, duplicates.
2. **Missing values** — quantify missingness, visualize missing streaks, reindex to a true
   minute-level `DatetimeIndex`, and impute with **time-based linear interpolation** (the
   correct choice for a continuous physical signal with contiguous missing blocks, as opposed
   to a naive mean fill).
3. **Anomaly detection & correction** — IQR-based outlier detection per column plus a
   **physical-consistency check** (`P ≈ V×I/1000`) to catch sensor glitches; anomalies are
   replaced with `NaN` and re-interpolated the same way as missing values.
4. **Datetime conversion & resampling** — builds the working `Global_active_power` series at
   **daily** resolution (configurable to hourly via one variable) — necessary to keep
   ARIMA/SARIMA/LSTM training tractable on a 2M-row series without losing trend/seasonality.
5. **EDA** — distributions, correlation heatmap, monthly/day-of-week/hourly/yearly seasonality.
6. **Trend & stationarity** — rolling mean/std, **ADF test**, **KPSS test**,
   **Mann-Kendall trend test**, and first-order / seasonal differencing.
7. **Decomposition** — classical additive & multiplicative decomposition, **STL**, ACF/PACF
   plots, and a **periodogram** to confirm dominant periodicities (weekly, yearly).
8. **Train/test split & shared metrics helper** — a single evaluation function
   (MAE, RMSE, MAPE, R²) used consistently by every model below.
9. **ARIMA & SARIMA** — grid search over `(p,d,q)` by AIC, best-model forecast with confidence
   intervals, an explicit side-by-side comparison of several `(p,d,q)` settings, and a
   `SARIMA(p,d,q)x(P,D,Q,7)` grid search for weekly seasonality with residual diagnostics.
10. **Exponential smoothing & regression** — Simple (single), Holt's (double), and
    Holt-Winters additive/multiplicative (triple) exponential smoothing, plus a time-series
    linear regression (trend + day-of-week dummies + lag-7 feature).
11. **Deep learning — RNN, LSTM, GRU** — sliding-window sequence generation, MinMax scaling,
    matched architectures/training regime for a fair comparison, training-curve diagnostics.
12. **Final comparison** — a single metrics table across every model, ranked by RMSE, with
    bar-chart comparisons and an overlay of all forecasts against the actual holdout.

## Model diagnostics (`model_diagnostics.ipynb`)

A separate notebook dedicated to checking whether each model's forecasts can be trusted,
rather than just reporting accuracy numbers. It runs a consistent battery of checks —
residual plot, ACF of residuals, **Ljung-Box test** (residual autocorrelation), histogram +
**Q-Q plot** + **Jarque-Bera test** (normality), **ARCH-LM test** (heteroskedasticity),
Actual-vs-Fitted and Residuals-vs-Fitted plots — against **every** model from the main
notebook: ARIMA, SARIMA, SES, Holt, Holt-Winters (additive & multiplicative), the time
series regression (plus Durbin-Watson and VIF multicollinearity checks), and RNN/LSTM/GRU
(plus an error-vs-forecast-horizon plot). It finishes with a single cross-model pass/fail
summary table.

**How to run it:** it reuses the fitted models and `train`/`test` data already in memory
from `household_power_timeseries.ipynb`, so run the main notebook first in the same Colab
session (or copy its cells to the top of this one). If those objects aren't found, its
"Rebuild required objects" cell will re-fit everything from scratch automatically.

## Notes & design choices

- **Why daily resolution for modeling?** The raw series has ~2.07M minute-level rows. Sections
  1–5 (review, cleaning, EDA) use the full resolution; from Section 6 onward the notebook
  aggregates to daily means/sums, which is standard for a series this long and keeps
  ARIMA/SARIMA parameter search and LSTM training feasible in Colab. Change `RULE = 'D'` to
  `RULE = 'H'` in Section 4 to re-run the entire downstream pipeline at hourly resolution.
- **Why time-based interpolation instead of mean/median fill?** Missing values occur in
  contiguous blocks (collection outages), not at random — a global mean fill would flatten
  those periods and distort trend/seasonality estimates. Time-weighted linear interpolation
  respects the actual elapsed time between valid readings.
- **Metrics reported for every model:** MAE, RMSE, MAPE, R² — all computed by the same
  `evaluate()` helper against the identical 30-day holdout, so results are directly comparable.

## Dataset source

UCI Machine Learning Repository — *Individual household electric power consumption Data Set*
(https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).
