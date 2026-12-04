"""Guideline step 7: forecast the held-out values and judge the forecasts honestly.

A forecast is only useful if it beats a naive benchmark:
    "zero"  tomorrow's return = 0   (random walk in price; use for S&P 500 returns)
    "last"  tomorrow = today        (random walk; use for log VIX)
    "mean"  tomorrow = training mean
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .models import Order, fit_arima, has_converged


def model_forecast(res, steps: int = config.HOLDOUT, alpha: float = config.ALPHA) -> pd.DataFrame:
    """Point forecast and (1 - alpha) interval for horizons 1..steps."""
    fc = res.get_forecast(steps=steps)
    ci = np.asarray(fc.conf_int(alpha=alpha))
    out = pd.DataFrame({
        "forecast": np.asarray(fc.predicted_mean),
        "lower": ci[:, 0],
        "upper": ci[:, 1],
    })
    out.index = pd.RangeIndex(1, steps + 1, name="h")
    return out


def naive_forecast(train: pd.Series, steps: int = config.HOLDOUT, method: str = "last") -> np.ndarray:
    if method == "last":
        value = float(train.iloc[-1])
    elif method == "zero":
        value = 0.0
    elif method == "mean":
        value = float(train.mean())
    else:
        raise ValueError("method must be 'last', 'zero' or 'mean'")
    return np.full(steps, value)


def holdout_table(fc: pd.DataFrame, actual: pd.Series, naive: np.ndarray) -> pd.DataFrame:
    """Side-by-side table for the report: date, actual, forecast, interval, naive, errors."""
    t = fc.copy()
    t.insert(0, "date", actual.index[: len(t)])
    t["actual"] = actual.to_numpy()[: len(t)]
    t["inside_interval"] = (t["actual"] >= t["lower"]) & (t["actual"] <= t["upper"])
    t["naive"] = naive[: len(t)]
    t["model_error"] = t["actual"] - t["forecast"]
    t["naive_error"] = t["actual"] - t["naive"]
    return t


def accuracy(table: pd.DataFrame) -> pd.Series:
    """RMSE / MAE for model and naive, plus interval coverage."""
    m, n = table["model_error"], table["naive_error"]
    return pd.Series({
        "RMSE_model": float(np.sqrt((m ** 2).mean())),
        "RMSE_naive": float(np.sqrt((n ** 2).mean())),
        "MAE_model": float(m.abs().mean()),
        "MAE_naive": float(n.abs().mean()),
        "interval_coverage": float(table["inside_interval"].mean()),
    })


def rolling_training_sizes(n: int, n_origins: int = config.ROLLING_ORIGINS,
                           max_h: int = config.MAX_HORIZON) -> range:
    last_end = n - max_h
    first_end = last_end - n_origins + 1
    if first_end < 50 or n_origins < 1 or max_h < 1:
        raise ValueError("invalid rolling-origin settings or insufficient training data")
    return range(first_end, last_end + 1)


def rolling_origin(
    y_train: pd.Series,
    order: Order,
    naive_method: str,
    n_origins: int = config.ROLLING_ORIGINS,
    max_h: int = config.MAX_HORIZON,
    *,
    retry_maxiter: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """README 5.3: repeat the 1..max_h forecast from many origins.

    Uses ONLY the training data, so the final 5-value hold-out stays untouched.
    The model order is fixed and parameters are re-estimated at every origin.
    With retry_maxiter set, retry failed fits and flag the retried origins.
    If that retry fails, use Powell initialized at the last parameter estimate.

    Returns (errors in long format, accuracy by horizon for model vs naive).
    """
    y = pd.Series(np.asarray(y_train, dtype=float))
    rows = []
    for end in rolling_training_sizes(len(y), n_origins, max_h):
        train, future = y.iloc[:end], y_train.iloc[end:end + max_h]
        fit = fit_arima(train, order)
        retried = retry_maxiter is not None and not has_converged(fit)
        if retried:
            fit = fit_arima(train, order, maxiter=retry_maxiter)
        used_powell = retried and not has_converged(fit)
        if used_powell:
            fit = fit_arima(train, order, maxiter=retry_maxiter, optimizer="powell", start_params=fit.params)
        if not has_converged(fit):
            raise RuntimeError(f"ARIMA{order} did not converge at rolling origin {train.size}")
        table = holdout_table(model_forecast(fit, steps=max_h), future,
                              naive_forecast(train, max_h, naive_method))
        table.insert(0, "origin_date", y_train.index[end - 1])
        table.insert(0, "origin", end)
        if retry_maxiter is not None:
            table["retried"] = retried
            table["used_powell"] = used_powell
        rows.append(table.reset_index())

    errors = pd.concat(rows, ignore_index=True)
    summary = errors.groupby("h").agg(
        origins=("origin", "size"),
        RMSE_model=("model_error", lambda e: float(np.sqrt((e ** 2).mean()))),
        RMSE_naive=("naive_error", lambda e: float(np.sqrt((e ** 2).mean()))),
        MAE_model=("model_error", lambda e: float(e.abs().mean())),
        MAE_naive=("naive_error", lambda e: float(e.abs().mean())),
        interval_coverage=("inside_interval", "mean"),
    )
    summary["model_beats_naive"] = summary["RMSE_model"] < summary["RMSE_naive"]
    return errors, summary
