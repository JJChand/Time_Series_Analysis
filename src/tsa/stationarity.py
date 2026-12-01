"""Guideline steps 2-3: is the series stationary, and does it need a transformation?

ADF and KPSS have OPPOSITE null hypotheses, so we always run both:
    ADF   H0: unit root (non-stationary)
    KPSS  H0: stationary
"""

import warnings

import pandas as pd
from scipy import stats

from . import config


def boxcox_lambda(x: pd.Series) -> float:
    """Maximum-likelihood Box-Cox lambda (positive data only).

    lambda near 0 -> take logs; near 1 -> no transformation needed.
    """
    x = x.dropna()
    if (x <= 0).any():
        raise ValueError("Box-Cox needs strictly positive data (use it on prices / VIX levels, not returns)")
    return float(stats.boxcox(x.to_numpy())[1])


def adf_test(x: pd.Series, regression: str = "c") -> dict:
    from statsmodels.tsa.stattools import adfuller

    stat, p, lags, nobs, *_ = adfuller(x.dropna(), regression=regression, autolag="AIC")
    return {"test": "ADF", "H0": "unit root", "stat": stat, "p_value": p, "lags": lags, "nobs": nobs, "p_is_bound": False}


def kpss_test(x: pd.Series, regression: str = "c") -> dict:
    from statsmodels.tsa.stattools import kpss

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stat, p, lags, _ = kpss(x.dropna(), regression=regression, nlags="auto")
    # KPSS p-values come from a lookup table; outside its range statsmodels
    # returns the boundary (0.01 or 0.10) and warns. We record that.
    bound = any("InterpolationWarning" in type(w.message).__name__ or "outside of the range" in str(w.message) for w in caught)
    return {"test": "KPSS", "H0": "stationary", "stat": stat, "p_value": p, "lags": lags, "nobs": len(x.dropna()), "p_is_bound": bound}


def interpret(adf_p: float, kpss_p: float, alpha: float = config.ALPHA) -> str:
    """Combine the two tests into one plain-language verdict."""
    adf_reject = adf_p < alpha     # evidence AGAINST a unit root
    kpss_reject = kpss_p < alpha   # evidence AGAINST stationarity
    if adf_reject and not kpss_reject:
        return "stationary (both tests agree)"
    if not adf_reject and kpss_reject:
        return "non-stationary (both tests agree)"
    if adf_reject and kpss_reject:
        return "conflicting: borderline / near unit root -> keep d=0 and d=1 candidates"
    return "inconclusive: low power -> keep d=0 and d=1 candidates"


def stationarity_table(series: dict[str, pd.Series], regression: str = "c", alpha: float = config.ALPHA) -> pd.DataFrame:
    """One row per series: ADF and KPSS results plus the combined verdict."""
    rows = []
    for name, x in series.items():
        a, k = adf_test(x, regression), kpss_test(x, regression)
        rows.append({
            "series": name,
            "n": a["nobs"],
            "ADF_stat": a["stat"], "ADF_p": a["p_value"],
            "KPSS_stat": k["stat"], "KPSS_p": k["p_value"],
            "KPSS_p_is_bound": k["p_is_bound"],
            "verdict": interpret(a["p_value"], k["p_value"], alpha),
        })
    return pd.DataFrame(rows).set_index("series")
