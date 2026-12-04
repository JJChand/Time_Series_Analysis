"""Smoke tests for the GARCH and HAR extensions on synthetic data."""

import numpy as np
import pytest

from tsa import garch


def _synthetic_garch(n: int = 500, omega: float = 0.05, alpha: float = 0.12, beta: float = 0.80, seed: int = 7):
    rng = np.random.default_rng(seed)
    eps = np.empty(n)
    h = np.empty(n)
    h[0] = omega / (1.0 - alpha - beta)
    eps[0] = np.sqrt(h[0]) * rng.normal()
    for t in range(1, n):
        h[t] = omega + alpha * eps[t - 1] ** 2 + beta * h[t - 1]
        eps[t] = np.sqrt(h[t]) * rng.normal()
    return 0.05 + eps


def test_fit_vol_and_variance_forecast_positive():
    pytest.importorskip("scipy")
    pytest.importorskip("statsmodels")

    y = _synthetic_garch()
    fit = garch.fit_vol(y, dist="t", q=0, dynamic=True)
    summary, coefs = garch.summarize_vol("synthetic_garch", y, fit)
    assert summary["AIC"] < summary["BIC"]
    assert {"omega", "alpha", "beta", "nu"} <= set(coefs.index)
    assert coefs.loc["alpha", "estimate"] + coefs.loc["beta", "estimate"] < 1.0

    var_fc = garch.forecast_garch_variance(fit, q=0, steps=5)
    assert len(var_fc) == 5 and (var_fc > 0).all()


def test_har_fit_and_forecast():
    pytest.importorskip("statsmodels")

    rng = np.random.default_rng(11)
    x = np.empty(250)
    x[0] = 2.8
    for t in range(1, 250):
        x[t] = 0.3 + 0.89 * x[t - 1] + 0.08 * rng.normal()
    fit = garch.fit_har(x, [1, 5, 22])
    fc = garch.forecast_har(x, fit, [1, 5, 22], steps=5)
    assert len(fc) == 5 and np.isfinite(fc).all()


def test_arma_garch_fit_and_forecast():
    pytest.importorskip("scipy")
    pytest.importorskip("statsmodels")

    rng = np.random.default_rng(19)
    x = np.empty(300)
    x[0] = 0.0
    for t in range(1, 300):
        x[t] = 0.85 * x[t - 1] + 5.0 * rng.normal()
    fit = garch.fit_arma_garch(x, (1, 0, True), burn=15)
    m, lo, hi = garch.forecast_arma_garch(x, fit, (1, 0, True), np.random.default_rng(1), steps=5, paths=2000)
    assert len(m) == 5 and (lo < hi).all()
