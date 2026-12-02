"""Smoke tests on synthetic data (no database needed).

Run from the repo root:  python -m pytest -q
Tests that need statsmodels are skipped automatically if it isn't installed.
"""

import numpy as np
import pandas as pd
import pytest

from tsa import config, data, transforms


# --- synthetic data ---------------------------------------------------------
def fake_ohlc(n=400, seed=0, start_price=100.0, vol=0.01):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-03", periods=n)
    close = start_price * np.exp(np.cumsum(rng.normal(0, vol, n)))
    open_ = close * np.exp(rng.normal(0, vol / 3, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, vol / 2, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, vol / 2, n)))
    return pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low, "close": close})


def ar1(n=800, phi=0.9, mu=3.0, sigma=0.08, seed=1):
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = mu
    for t in range(1, n):
        x[t] = mu + phi * (x[t - 1] - mu) + rng.normal(0, sigma)
    return pd.Series(x, index=pd.bdate_range("2023-01-03", periods=n), name="ar1")


# --- transforms (numpy/pandas only) -----------------------------------------
def test_log_return_matches_definition():
    close = pd.Series([6000.0, 6600.0, 5940.0])
    r = transforms.log_return(close)
    assert len(r) == 2
    assert r.iloc[0] == pytest.approx(100 * np.log(1.1))
    assert r.sum() == pytest.approx(100 * np.log(5940 / 6000))   # log returns add up


def test_parkinson_nonnegative_and_zero_for_flat_day():
    high = pd.Series([101.0, 100.0])
    low = pd.Series([99.0, 100.0])
    v = transforms.parkinson_variance(high, low)
    assert (v >= 0).all() and v.iloc[1] == 0


# --- data contract (numpy/pandas only) ----------------------------------------
def test_validate_rejects_bad_rows():
    df = fake_ohlc(10)
    df.loc[3, "high"] = df.loc[3, "low"] / 2
    with pytest.raises(ValueError, match="high < low"):
        data.validate(df, "test")


def test_snapshot_roundtrip_align_and_split(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SNAPSHOT_DIR", tmp_path)
    sp = fake_ohlc(300, seed=1)
    vx = fake_ohlc(300, seed=2, start_price=15, vol=0.05).drop(index=[10, 20])  # 2 missing days
    data.freeze_snapshot("sp500", sp)
    data.freeze_snapshot("vix", vx)
    aligned = data.load_aligned(start="2023-01-01", end="2030-01-01")
    assert aligned["sp500"].index.equals(aligned["vix"].index)
    assert len(aligned["sp500"]) == 298
    train, test = data.split_holdout(aligned["sp500"]["close"])
    assert len(test) == config.HOLDOUT and train.index.max() < test.index.min()


def test_database_loader_rejects_unknown_series():
    with pytest.raises(ValueError, match="Unknown database series"):
        data.load_from_database("missing")


def test_model_selection_excludes_nonconverged_fits():
    from tsa import models

    table = pd.DataFrame({
        "AIC": [10.0, 12.0, 11.0],
        "converged": [False, True, True],
        "LB_p_K5": [.6, .6, .01],
        "LB_p_K10": [.6, .6, .6],
        "LB_p_K20": [.6, .6, .6],
    }, index=["nonconverged", "adequate", "rejected"])
    assert models.select_by_aic(table) == "adequate"


# --- statsmodels-dependent ----------------------------------------------------
def test_stationarity_verdicts():
    pytest.importorskip("statsmodels")
    from tsa import stationarity

    rng = np.random.default_rng(3)
    wn = pd.Series(rng.normal(size=800))
    rw = pd.Series(np.cumsum(rng.normal(size=800)))
    t = stationarity.stationarity_table({"white noise": wn, "random walk": rw})
    assert t.loc["white noise", "verdict"].startswith("stationary")
    assert not t.loc["random walk", "verdict"].startswith("stationary")


def test_ar1_recovered_and_pipeline_runs():
    pytest.importorskip("statsmodels")
    from tsa import forecast, models

    y = ar1()
    train, test = data.split_holdout(y)
    table = models.compare_models(train, [(1, 0, 0), (0, 0, 1), (2, 0, 0)])
    assert {"AIC", "LB_p_K5", "ML_p_K20"} <= set(table.columns)
    assert models.select_by_aic(table) in table.index

    res = models.fit_arima(train, (1, 0, 0))
    assert res.params["ar.L1"] == pytest.approx(0.9, abs=0.05)

    over = models.overfit_check(train, (1, 0, 0))
    assert len(over) == 2

    fc = forecast.model_forecast(res)
    hold = forecast.holdout_table(fc, test, forecast.naive_forecast(train, method="last"))
    assert len(hold) == config.HOLDOUT and (hold["lower"] < hold["upper"]).all()

    _, roll = forecast.rolling_origin(train, (1, 0, 0), naive_method="last", n_origins=10)
    assert list(roll.index) == [1, 2, 3, 4, 5]


def test_arima_with_differencing_residuals_skip_startup():
    pytest.importorskip("statsmodels")
    from tsa import models

    y = pd.Series(np.cumsum(np.random.default_rng(4).normal(size=400))) + 50
    res = models.fit_arima(y, (0, 1, 1))
    r = models.residuals(res)
    assert len(y) - 2 <= len(r) <= len(y) - 1
    assert abs(r.iloc[0]) < 10   # the first raw residual would be ~50 (the level)
