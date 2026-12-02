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


# --- influence checks (numpy/scipy only) --------------------------------------
from tsa import influence


def _noise_with_planted_pair(n=500, seed=5, lag=3):
    rng = np.random.default_rng(seed)
    x = pd.Series(rng.normal(size=n), index=pd.bdate_range("2023-01-03", periods=n))
    x.iloc[200], x.iloc[200 + lag] = -12.0, 12.0     # one extreme pair, lag apart
    return x


def test_contributions_add_up_and_find_the_planted_pair():
    x = _noise_with_planted_pair()
    c = influence.contributions(x, 3)
    z = x - x.mean()
    rho = (z.iloc[3:].to_numpy() * z.iloc[:-3].to_numpy()).sum() / (z ** 2).sum()
    assert c["contribution"].sum() == pytest.approx(rho)
    assert c.loc[0, "date"] == x.index[203] and c.loc[0, "date_lagged"] == x.index[200]


def test_leave_one_month_out_removes_the_planted_feature():
    x = _noise_with_planted_pair()
    loo = influence.leave_one_month_out(x, 3)
    month = x.index[200].to_period("M")
    assert abs(loo[month]) < 0.1 < abs(influence.contributions(x, 3)["contribution"].sum())


def test_robust_band_is_wider_under_a_variance_burst():
    rng = np.random.default_rng(6)
    x = pd.Series(np.r_[rng.normal(size=400), 5 * rng.normal(size=100), rng.normal(size=400)])
    t = influence.robust_acf(x, nlags=5)
    assert (t["band_robust"] > t["band_usual"]).all()
    assert influence.robust_portmanteau(x, lags=(5,))["p_value"].iloc[0] > 0.001


def test_extreme_dates_and_pulse_dummies():
    x = _noise_with_planted_pair()
    ex = influence.extreme_dates(x, threshold=5)
    assert set(ex.index) == {x.index[200], x.index[203]}
    d = influence.pulse_dummies(x.index, ex.index)
    assert d.shape == (len(x), 2) and d.to_numpy().sum() == 2


def test_dm_test_detects_a_clearly_worse_forecast():
    e = np.random.default_rng(7).normal(size=60)
    out = influence.dm_test(e, 2 * e)
    assert out["DM"] < 0 and out["p_value"] < 0.01


# --- statsmodels-dependent additions --------------------------------------------
def test_fit_arima_with_pulse_dummy_and_half_life():
    pytest.importorskip("statsmodels")
    from tsa import models

    y = ar1(phi=0.9)
    y.iloc[300] += 1.5
    d = influence.pulse_dummies(y.index, [y.index[300]])
    res = models.fit_arima(y, (1, 0, 0), exog=d)
    assert f"pulse_{y.index[300].date()}" in res.params.index
    assert models.half_life(models.fit_arima(ar1(phi=0.9), (1, 0, 0))) in (6.0, 7.0, 8.0)
    assert np.isnan(models.half_life(models.fit_arima(y, (0, 1, 1))))
