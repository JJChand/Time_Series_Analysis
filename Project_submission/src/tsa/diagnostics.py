"""Guideline step 5b: is the fitted model adequate?

Ljung-Box on residuals checks the MEAN: is anything predictable left?
McLeod-Li (= Ljung-Box on squared residuals) checks the VARIANCE: is the
SIZE of the residuals still predictable (volatility clustering)? -> SQ3
"""

import pandas as pd

from . import config


def ljung_box(resid: pd.Series, lags=config.LJUNG_BOX_LAGS, model_df: int = 0) -> pd.DataFrame:
    """Ljung-Box Q statistic and p-value at each K in `lags`.

    model_df = p + q of the fitted ARMA, so the chi-square degrees of freedom
    are K - p - q, as in the textbook. (p-value is NaN when K <= p + q.)
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox

    out = acorr_ljungbox(pd.Series(resid).dropna(), lags=list(lags), model_df=model_df, return_df=True)
    out.index.name = "K"
    return out.rename(columns={"lb_stat": "Q", "lb_pvalue": "p_value"})


def mcleod_li(resid: pd.Series, lags=config.LJUNG_BOX_LAGS) -> pd.DataFrame:
    """McLeod-Li test: Ljung-Box applied to squared (demeaned) residuals.

    Small p-values = volatility clustering / ARCH effects remain.
    """
    r = pd.Series(resid).dropna()
    return ljung_box((r - r.mean()) ** 2, lags=lags, model_df=0)


def adequacy_row(resid: pd.Series, p: int, q: int, lags=config.LJUNG_BOX_LAGS) -> dict:
    """Flatten both tests into one dict, e.g. {'LB_p_K5': .., 'ML_p_K5': ..}."""
    lb = ljung_box(resid, lags, model_df=p + q)
    ml = mcleod_li(resid, lags)
    row = {f"LB_p_K{k}": lb.loc[k, "p_value"] for k in lags}
    row.update({f"ML_p_K{k}": ml.loc[k, "p_value"] for k in lags})
    return row
