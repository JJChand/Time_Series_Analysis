"""Shared toolkit for the S&P 500 / VIX time-series case study.

analysis/sp500.py imports from here. The VIX analysis (written by the VIX
teammate) can import the same functions, so both series go through identical
tests, settings and evaluation. That keeps the side-by-side comparison fair.

Modules
-------
config        Project-wide settings (sample window, hold-out size, Ljung-Box lags, paths)
data          Loading, validating, aligning and splitting the data (database loader: TODO)
transforms    Log returns, log levels, Parkinson realized volatility
stationarity  Box-Cox lambda, ADF and KPSS tests (guideline steps 2-3)
models        ARIMA fitting, candidate comparison, overfitting check, AIC selection (steps 4-6)
diagnostics   Ljung-Box at several K, McLeod-Li on squared residuals (step 5b)
forecast      Hold-out forecast, naive benchmark, rolling-origin evaluation (step 7)
plots         Time plots, ACF/PACF, forecast plots
"""
