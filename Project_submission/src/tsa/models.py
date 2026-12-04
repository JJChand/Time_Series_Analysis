"""Guideline steps 4-6: specify, estimate (MLE), check, overfit, select by AIC."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import config
from .diagnostics import adequacy_row

Order = tuple[int, int, int]


def _as_plain_series(y: pd.Series) -> pd.Series:
    """statsmodels warns about date indexes without a fixed frequency (trading
    days have gaps). We fit on a plain 0..n-1 index and keep dates outside."""
    return pd.Series(np.asarray(y, dtype=float), name=getattr(y, "name", None))


def fit_arima(y: pd.Series, order: Order, exog: pd.DataFrame | None = None,
              *, maxiter: int | None = None, optimizer: str | None = None, start_params=None):
    """Fit ARIMA(p,d,q) by (exact Gaussian) maximum likelihood.

    A constant (mean) is included when d = 0; for d >= 1 it is left out
    (a constant there would mean a deterministic drift).
    `exog` (optional) adds regressors, e.g. influence.pulse_dummies; it must
    have one row per observation of y, on a plain 0..n-1 index.
    """
    from statsmodels.tsa.arima.model import ARIMA

    trend = "c" if order[1] == 0 else "n"
    if exog is not None:
        exog = pd.DataFrame(exog).reset_index(drop=True)
        if len(exog) != len(y):
            raise ValueError("exog must have one row per observation of y")
    method_kwargs = {}
    if maxiter is not None:
        method_kwargs["maxiter"] = maxiter
    if optimizer is not None:
        method_kwargs["method"] = optimizer
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence chatter; check res.mle_retvals if worried
        return ARIMA(_as_plain_series(y), exog=exog, order=order, trend=trend).fit(
            start_params=start_params, method_kwargs=method_kwargs,
        )


def residuals(res) -> pd.Series:
    """Residuals without the start-up values that differencing makes meaningless."""
    burn = max(int(getattr(res, "loglikelihood_burn", 0)), int(getattr(res.model, "k_diff", 0)))
    return pd.Series(res.resid).iloc[burn:]


def residuals_dated(res, index: pd.Index) -> pd.Series:
    """residuals(res) with the dates of the fitted series put back."""
    r = residuals(res)
    return pd.Series(r.to_numpy(), index=pd.Index(index)[r.index], name="residual")


def psi_weights(res, steps: int = 250) -> np.ndarray:
    """Impulse response (psi weights) of the fitted ARMA part: how much of a
    one-unit shock is left after h days, h = 0..steps. Ignores differencing."""
    from statsmodels.tsa.arima_process import arma2ma

    ar = np.r_[1.0, -np.asarray(res.arparams, dtype=float)]
    ma = np.r_[1.0, np.asarray(res.maparams, dtype=float)]
    return arma2ma(ar, ma, lags=steps + 1)


def half_life(res, steps: int = 250) -> float:
    """First day h at which less than half of a shock remains (|psi_h| <= 0.5).

    Only meaningful for d = 0 (stationary) models. NaN if not reached in `steps`.
    """
    if int(getattr(res.model, "k_diff", 0)) != 0:
        return float("nan")
    psi = np.abs(psi_weights(res, steps))
    hit = np.flatnonzero(psi[1:] <= 0.5)
    return float(hit[0] + 1) if hit.size else float("nan")


def has_converged(res) -> bool:
    return bool((res.mle_retvals or {}).get("converged", True))


def coef_table(res) -> pd.DataFrame:
    """Estimates, standard errors and p-values (for the report)."""
    return pd.DataFrame({"coef": res.params, "std_err": res.bse, "z": res.tvalues, "p_value": res.pvalues})


def compare_models(y: pd.Series, orders: list[Order], lags=config.LJUNG_BOX_LAGS) -> pd.DataFrame:
    """Fit every candidate and collect AIC/BIC plus Ljung-Box and McLeod-Li p-values.

    One row per model, sorted by AIC. Failed fits are kept with an error note
    so nothing disappears silently.
    """
    rows = []
    for order in orders:
        p, d, q = order
        row = {"model": f"ARIMA{order}", "p": p, "d": d, "q": q}
        try:
            res = fit_arima(y, order)
            arma = [n for n in res.params.index if n.startswith(("ar.", "ma."))]
            row.update({
                "AIC": res.aic, "BIC": res.bic, "loglik": res.llf,
                "max_coef_p": float(res.pvalues[arma].max()) if arma else np.nan,
                "converged": has_converged(res),
            })
            row.update(adequacy_row(residuals(res), p, q, lags))
        except Exception as exc:  # keep going; report the failure
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    table = pd.DataFrame(rows).set_index("model")
    return table.sort_values("AIC", na_position="last") if "AIC" in table else table


def is_adequate(row: pd.Series, alpha: float = config.ALPHA, lags=config.LJUNG_BOX_LAGS) -> bool:
    """Adequate in the MEAN = Ljung-Box not rejected at any K (NaN p-values ignored)."""
    ps = [row.get(f"LB_p_K{k}") for k in lags]
    ps = [p for p in ps if p is not None and not pd.isna(p)]
    return bool(ps) and min(ps) > alpha


def select_by_aic(table: pd.DataFrame, alpha: float = config.ALPHA) -> str | None:
    """Return the lowest AIC among converged fits with adequate mean residuals."""
    if "AIC" not in table:
        return None
    ok = table[table["converged"].eq(True) & np.isfinite(table["AIC"])
               & table.apply(is_adequate, axis=1, alpha=alpha)]
    return None if ok.empty else ok["AIC"].idxmin()


def overfit_check(y: pd.Series, order: Order, alpha: float = config.ALPHA) -> pd.DataFrame:
    """Guideline 5c: add one AR term, then one MA term.

    The original model is supported if the extra coefficient is NOT significant
    and AIC does not improve.
    """
    p, d, q = order
    base = fit_arima(y, order)
    rows = []
    for label, bigger, new_param in [
        ("add AR term", (p + 1, d, q), f"ar.L{p + 1}"),
        ("add MA term", (p, d, q + 1), f"ma.L{q + 1}"),
    ]:
        res = fit_arima(y, bigger)
        coef = res.params.get(new_param, np.nan)
        pval = res.pvalues.get(new_param, np.nan)
        converged = has_converged(res)
        rows.append({
            "check": label,
            "bigger_model": f"ARIMA{bigger}",
            "new_param": new_param,
            "new_coef": coef,
            "new_coef_p": pval,
            "converged": converged,
            "delta_AIC": res.aic - base.aic,   # negative = bigger model fits better
            "supports_original": bool(converged and pval > alpha and res.aic >= base.aic),
        })
    return pd.DataFrame(rows).set_index("check")
