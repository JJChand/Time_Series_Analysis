"""Is a fitted feature real, or produced by a few extreme days?

Why this module exists
----------------------
Standard ACF bands (±1.96/√n) and Ljung-Box assume a CONSTANT variance.
Our McLeod-Li results show the variance is NOT constant (volatility clusters),
so those bands are too narrow and a single extreme episode can create an
"significant" autocorrelation. Every function here answers one question:

    contributions        Which pairs of days build the lag-k autocorrelation?
    leave_one_month_out  Does the lag-k autocorrelation survive without each month?
    robust_acf           Is it significant with variance-robust standard errors?
    robust_portmanteau   Ljung-Box-style joint test with robust standard errors
    extreme_dates        Which days are extreme (robust z-score)?
    pulse_dummies        0/1 regressors that neutralize those days in a refit
    dm_test              Does one model forecast better than another (Diebold-Mariano)?

All functions use numpy/scipy only, so they also run without statsmodels.
The same tests are applied to the S&P 500 and the VIX for consistency.

References
----------
Robust autocorrelation standard errors: Lo & MacKinlay (1989); Romano & Thombs (1996).
Diebold & Mariano (1995); small-sample correction: Harvey, Leybourne & Newbold (1997).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config


def _demeaned(x: pd.Series) -> pd.Series:
    x = pd.Series(x).dropna().astype(float)
    return x - x.mean()


# -----------------------------------------------------------------------------
# 1. Where does the lag-k autocorrelation come from?
# -----------------------------------------------------------------------------
def contributions(x: pd.Series, lag: int) -> pd.DataFrame:
    """Split the sample autocorrelation at `lag` into one term per pair of days.

    rho_k = sum_t x_t * x_{t-k} / sum_t x_t^2   (x demeaned)
    so each pair (t-k, t) contributes x_t * x_{t-k} / sum x^2, and the
    contributions add up exactly to rho_k. Sorted by absolute size.
    """
    z = _demeaned(x)
    den = float((z ** 2).sum())
    cur, prev = z.iloc[lag:], z.iloc[:-lag]
    out = pd.DataFrame({
        "date": cur.index,
        "date_lagged": prev.index,
        "value": cur.to_numpy(),
        "value_lagged": prev.to_numpy(),
        "contribution": cur.to_numpy() * prev.to_numpy() / den,
    })
    out["share_of_rho"] = out["contribution"] / out["contribution"].sum()
    return out.reindex(out["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def leave_one_month_out(x: pd.Series, lag: int) -> pd.Series:
    """Lag-k autocorrelation recomputed without each calendar month.

    For month m, drop every product x_t * x_{t-k} that touches m and drop m's
    observations from the denominator. Nothing is glued together, so no
    artificial pairs across the gap are created. Needs a DatetimeIndex.
    """
    z = _demeaned(x)
    if not isinstance(z.index, pd.DatetimeIndex):
        raise TypeError("leave_one_month_out needs a DatetimeIndex")
    v = z.to_numpy()
    month = z.index.to_period("M")
    prod = v[lag:] * v[:-lag]
    out = {}
    for m in month.unique():
        inside = np.asarray(month == m)
        keep_pair = ~(inside[lag:] | inside[:-lag])
        out[m] = prod[keep_pair].sum() / (v[~inside] ** 2).sum()
    return pd.Series(out, name=f"rho_{lag}_without_month").rename_axis("month_removed")


# -----------------------------------------------------------------------------
# 2. Significance with variance-robust standard errors
# -----------------------------------------------------------------------------
def robust_acf(x: pd.Series, nlags: int = config.ACF_LAGS, alpha: float = config.ALPHA) -> pd.DataFrame:
    """Sample ACF with the usual and a heteroskedasticity-robust standard error.

    usual  se_k = 1 / sqrt(n)                          (assumes constant variance)
    robust se_k = sqrt(sum x_t^2 x_{t-k}^2) / sum x_t^2 (allows volatility clustering)
    """
    z = _demeaned(x).to_numpy()
    n, den = len(z), float((z ** 2).sum())
    crit = stats.norm.ppf(1 - alpha / 2)
    rows = []
    for k in range(1, nlags + 1):
        prod = z[k:] * z[:-k]
        rho = prod.sum() / den
        se_rob = np.sqrt((prod ** 2).sum()) / den
        rows.append({
            "lag": k, "acf": rho,
            "band_usual": crit / np.sqrt(n), "band_robust": crit * se_rob,
            "z_robust": rho / se_rob,
            "p_robust": 2 * stats.norm.sf(abs(rho / se_rob)),
        })
    out = pd.DataFrame(rows).set_index("lag")
    out["significant_usual"] = out["acf"].abs() > out["band_usual"]
    out["significant_robust"] = out["p_robust"] < alpha
    return out


def robust_portmanteau(x: pd.Series, lags=config.LJUNG_BOX_LAGS, model_df: int = 0) -> pd.DataFrame:
    """Joint test that autocorrelations 1..K are zero, with robust standard errors.

    Q*_K = sum_{k<=K} (rho_k / se_robust_k)^2  ~  chi-square(K - model_df).
    Compare with Ljung-Box: if Ljung-Box rejects but Q* does not, the
    rejection came from changing variance, not from predictable returns.
    """
    table = robust_acf(x, nlags=max(lags))
    rows = []
    for k in lags:
        q = float((table["z_robust"].iloc[:k] ** 2).sum())
        df = k - model_df
        rows.append({"K": k, "Q_robust": q, "df": df,
                     "p_value": float(stats.chi2.sf(q, df)) if df > 0 else np.nan})
    return pd.DataFrame(rows).set_index("K")


# -----------------------------------------------------------------------------
# 3. Neutralizing extreme days in a refit
# -----------------------------------------------------------------------------
def robust_z(x: pd.Series) -> pd.Series:
    """(x - median) / (1.4826 * MAD): a z-score that extreme values cannot inflate."""
    x = pd.Series(x).astype(float)
    mad = float((x - x.median()).abs().median())
    return (x - x.median()) / (1.4826 * mad)


def extreme_dates(x: pd.Series, threshold: float = config.OUTLIER_ROBUST_Z) -> pd.DataFrame:
    """Observations with |robust z| above `threshold`, largest first."""
    z = robust_z(x)
    hit = z[z.abs() > threshold]
    out = pd.DataFrame({"value": pd.Series(x).loc[hit.index], "robust_z": hit})
    return out.reindex(out["robust_z"].abs().sort_values(ascending=False).index)


def pulse_dummies(index: pd.Index, dates) -> pd.DataFrame:
    """One 0/1 column per date (1 on that day only), on a plain 0..n-1 index
    so it lines up with models.fit_arima. Column names: 'pulse_YYYY-MM-DD'."""
    index = pd.DatetimeIndex(index)
    cols = {}
    for d in pd.DatetimeIndex(dates):
        if d not in index:
            raise KeyError(f"{d.date()} is not in the series")
        cols[f"pulse_{d.date()}"] = (index == d).astype(float)
    return pd.DataFrame(cols, index=pd.RangeIndex(len(index)))


# -----------------------------------------------------------------------------
# 4. Out-of-sample: is one forecast really better?
# -----------------------------------------------------------------------------
def dm_test(e_model: np.ndarray, e_bench: np.ndarray, h: int = 1, power: int = 2) -> dict:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold correction.

    d_t = |e_model|^power - |e_bench|^power. H0: equal accuracy (mean d = 0).
    Negative statistic = model more accurate. The long-run variance uses
    h-1 autocovariances because h-step errors from consecutive origins overlap.
    """
    d = np.abs(np.asarray(e_model, float)) ** power - np.abs(np.asarray(e_bench, float)) ** power
    d = d[np.isfinite(d)]
    n = len(d)
    dbar = d.mean()
    dc = d - dbar
    lrv = dc @ dc / n + 2 * sum((dc[k:] @ dc[:-k]) / n for k in range(1, h))
    if lrv <= 0:
        return {"n": n, "mean_loss_diff": dbar, "DM": np.nan, "p_value": np.nan}
    dm = dbar / np.sqrt(lrv / n)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return {"n": n, "mean_loss_diff": float(dbar), "DM": float(dm),
            "p_value": float(2 * stats.t.sf(abs(dm), df=n - 1))}


def dm_by_horizon(errors_model: pd.DataFrame, errors_bench: pd.DataFrame,
                  model_col: str = "model_error", bench_col: str = "model_error") -> pd.DataFrame:
    """DM test at each horizon, matching two forecast_rolling_origin error tables
    on (origin, h). Use bench_col='naive_error' to test against the naive forecast."""
    merged = errors_model[["origin", "h", model_col]].merge(
        errors_bench[["origin", "h", bench_col]], on=["origin", "h"], suffixes=("_m", "_b"))
    mc = model_col + "_m" if model_col == bench_col else model_col
    bc = bench_col + "_b" if model_col == bench_col else bench_col
    rows = {h: dm_test(g[mc].to_numpy(), g[bc].to_numpy(), h=int(h)) for h, g in merged.groupby("h")}
    return pd.DataFrame(rows).T.rename_axis("h")
