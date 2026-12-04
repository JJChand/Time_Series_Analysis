"""GARCH(1,1), joint ARMA-GARCH, and HAR-VIX extensions (README section 5.4)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import expit, gammaln, logit
from scipy.stats import norm, t as student_t
from statsmodels.api import OLS, add_constant
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tools.numdiff import approx_fprime, approx_hess3
from statsmodels.tsa.arima_process import arma2ma

from . import config


def ljung_box_pvalues(x: np.ndarray, df: int = 0, lags=config.LJUNG_BOX_LAGS) -> list[float]:
    """Ljung-Box p-values at the configured lags."""
    return acorr_ljungbox(x, lags=list(lags), model_df=df)["lb_pvalue"].to_list()


def qlike(vol2: np.ndarray | float, actual2: np.ndarray | float) -> np.ndarray | float:
    """QLIKE variance loss: ln(sigma^2) + actual^2 / sigma^2."""
    return np.log(vol2) + actual2 / vol2


def hac_mean_ci(loss_diff: np.ndarray, maxlags: int = 3) -> tuple[float, float, float]:
    """Mean loss improvement and HAC 95% confidence interval."""
    arr = np.asarray(loss_diff, dtype=float)
    fit = OLS(arr, np.ones(len(arr))).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    ci = fit.conf_int()[0]
    return float(fit.params[0]), float(ci[0]), float(ci[1])


# -----------------------------------------------------------------------------
# 1. Constant-mean / MA(q) GARCH(1,1) MLE (S&P 500 & two-stage residual models)
# -----------------------------------------------------------------------------
def fit_vol(
    y: np.ndarray,
    dist: str = "t",
    q: int = 0,
    dynamic: bool = True,
    fixed_mu: bool = False,
):
    """Fit constant-mean or MA(q) GARCH(1,1) (or homoskedastic benchmark) by MLE."""
    arr = np.asarray(y, dtype=float)
    centered = arr - np.mean(arr)
    w = 0.94 ** np.arange(min(75, len(arr)))
    backcast = float(np.average(centered[: len(w)] ** 2, weights=w))
    mean_count = q + 1
    var_count = 3 if dynamic else 1

    names = ["mu", *[f"theta{i}" for i in range(1, q + 1)], "omega"]
    if dynamic:
        names += ["alpha", "beta"]
    if dist == "t":
        names += ["nu"]

    def states(p):
        eps = arr - p[0]
        if q:
            eps = lfilter([1.0], np.r_[1.0, p[1:mean_count]], eps)
        omega = p[mean_count]
        if not dynamic:
            return eps, np.full(len(arr), omega)
        alpha, beta = p[mean_count + 1 : mean_count + 3]
        h, _ = lfilter(
            [1.0],
            [1.0, -beta],
            omega + alpha * np.r_[backcast, eps[:-1] ** 2],
            zi=[beta * backcast],
        )
        return eps, h

    def neg_ll_obs(p):
        eps, h = states(p)
        if dist == "normal":
            return 0.5 * (np.log(2 * np.pi * h) + eps ** 2 / h)
        nu = p[-1]
        return (
            gammaln(nu / 2)
            - gammaln((nu + 1) / 2)
            + 0.5 * np.log(np.pi * (nu - 2) * h)
            + (nu + 1) / 2 * np.log1p(eps ** 2 / ((nu - 2) * h))
        )

    def obj(p):
        return float(neg_ll_obs(p).sum() / len(arr))

    v0 = float(np.var(arr))
    x = [
        0.0 if fixed_mu else float(np.median(arr)),
        *([0.0] * q),
        *((v0 * 0.06, 0.12, 0.82) if dynamic else (v0,)),
    ]
    bounds = [
        (0.0, 0.0) if fixed_mu else (-2.0, 2.0),
        *([(-0.30, 0.30)] * q),
        (1e-8, max(25.0, 100.0 * v0)),
    ]
    if dynamic:
        bounds += [(0.0, 0.999), (0.0, 0.999)]
    if dist == "t":
        x += [7.0]
        bounds += [(2.05, 150.0)]

    cons = [{"type": "ineq", "fun": lambda p: 1.0 - np.sum(p[mean_count + 1 : mean_count + 3])}] if dynamic else []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Values in x were outside bounds")
        result = minimize(
            obj,
            x,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 300, "ftol": 1e-12},
        )
    if not result.success:
        raise RuntimeError(f"GARCH optimization failed: {result.message}")
    p = result.x
    eps, h = states(p)
    if not (h > 0).all():
        raise RuntimeError("Non-positive conditional variance encountered.")
    if dynamic:
        omega, alpha, beta = p[mean_count : mean_count + var_count]
        np.testing.assert_allclose(h[1:], omega + alpha * eps[:-1] ** 2 + beta * h[:-1])
    return p, names, eps, h, neg_ll_obs


def summarize_vol(name: str, y: np.ndarray, fit, mean_df: int = 0) -> tuple[dict, pd.DataFrame]:
    """Compute information criteria, robust sandwich SEs, and standardized-residual tests."""
    p, names, eps, h, nll = fit
    s = approx_fprime(p, nll, centered=True)
    inv_hess = np.linalg.inv(approx_hess3(p, lambda x: nll(x).sum()))
    se = np.sqrt(np.diag(inv_hess @ (s.T @ s) @ inv_hess))
    stats = p / se
    k = len(p)
    total_nll = float(np.sum(nll(p)))
    std = eps / np.sqrt(h)

    lb_raw_sq = ljung_box_pvalues(eps ** 2)
    lb_std = ljung_box_pvalues(std, df=mean_df)
    lb_std_sq = ljung_box_pvalues(std ** 2)
    arch_lm_p = float(het_arch(std, nlags=10, ddof=mean_df)[1])

    summary = {
        "model": name,
        "n": len(y),
        "k": k,
        "loglik": -total_nll,
        "AIC": 2 * (total_nll + k),
        "BIC": 2 * total_nll + k * np.log(len(y)),
        "LB_raw_sq_K5": lb_raw_sq[0],
        "LB_raw_sq_K10": lb_raw_sq[1],
        "LB_raw_sq_K20": lb_raw_sq[2],
        "LB_std_K5": lb_std[0],
        "LB_std_K10": lb_std[1],
        "LB_std_K20": lb_std[2],
        "LB_std_sq_K5": lb_std_sq[0],
        "LB_std_sq_K10": lb_std_sq[1],
        "LB_std_sq_K20": lb_std_sq[2],
        "ARCH_LM10_p": arch_lm_p,
    }
    coefs = pd.DataFrame(
        {"estimate": p, "robust_se": se, "p_value": 2 * norm.sf(np.abs(stats))},
        index=pd.Index(names, name="parameter"),
    )
    return summary, coefs


def forecast_garch_variance(fit, q: int = 0, steps: int = config.MAX_HORIZON) -> np.ndarray:
    """Multi-step analytical conditional variance forecast h_{T+1}, ..., h_{T+steps}."""
    p, _, eps, h, _ = fit
    omega, alpha, beta = p[q + 1 : q + 4]
    out = [float(omega + alpha * eps[-1] ** 2 + beta * h[-1])]
    for _ in range(steps - 1):
        out.append(float(omega + (alpha + beta) * out[-1]))
    return np.asarray(out, dtype=float)


def verify_sp500_garch_mle(y: np.ndarray, target_fit) -> dict:
    """Independent Nelder-Mead / scipy.stats.t cross-check of S&P 500 GARCH(1,1)."""
    p0 = target_fit[0]
    arr = np.asarray(y, dtype=float)
    w = 0.94 ** np.arange(min(75, len(arr)))
    backcast = float(np.average((arr[: len(w)] - np.mean(arr)) ** 2, weights=w))

    def independently_fitted(p):
        mu, omega, alpha, beta, nu = p
        resid = arr - mu
        h = np.empty(len(arr))
        h[0] = omega + (alpha + beta) * backcast
        for i in range(1, len(arr)):
            h[i] = omega + alpha * resid[i - 1] ** 2 + beta * h[i - 1]
        scale = np.sqrt(h * (nu - 2) / nu)
        return float(-student_t.logpdf(resid, df=nu, scale=scale).sum()), h

    def untransform(x):
        omega = np.exp(x[1])
        persistence = expit(x[2])
        alpha = persistence * expit(x[3])
        beta = persistence - alpha
        return np.array([x[0], omega, alpha, beta, 2.0 + np.exp(x[4])])

    res = minimize(
        lambda x: independently_fitted(untransform(x))[0],
        [0.0, np.log(0.12), logit(0.8), logit(0.3), np.log(8.0)],
        method="Nelder-Mead",
        options={"maxiter": 2000, "xatol": 1e-9, "fatol": 1e-10},
    )
    if not res.success:
        raise RuntimeError(f"Independent Nelder-Mead verification failed: {res.message}")
    p_ind = untransform(res.x)
    nll_diff = abs(res.fun - float(target_fit[-1](p0).sum()))
    max_param_diff = float(np.max(np.abs(p_ind - p0)))
    np.testing.assert_allclose(independently_fitted(p0)[1], target_fit[3], atol=1e-12)
    return {"nll_diff": float(nll_diff), "max_abs_param_diff": max_param_diff}


# -----------------------------------------------------------------------------
# 2. HAR-VIX & Engle-Ng sign/size bias helpers
# -----------------------------------------------------------------------------
def har_design_row(x: np.ndarray | list[float], lags: list[int]) -> np.ndarray:
    """Trailing lag averages for HAR / AR(1) regressions."""
    return np.array([np.mean(x[-k:]) for k in lags], dtype=float)


def fit_har(x: np.ndarray, lags: list[int]):
    """OLS fit of x_t on constant and trailing horizon averages."""
    arr = np.asarray(x, dtype=float)
    k = max(lags)
    regressors = np.array([har_design_row(arr[:i], lags) for i in range(k, len(arr))])
    return OLS(arr[k:], add_constant(regressors, has_constant="add")).fit()


def forecast_har(x: np.ndarray, fit, lags: list[int], steps: int = config.MAX_HORIZON) -> np.ndarray:
    """Iterative multi-step point forecasts from a fitted HAR / AR(1) regression."""
    history = list(np.asarray(x, dtype=float))
    for _ in range(steps):
        history.append(float(np.r_[1.0, har_design_row(history, lags)] @ fit.params))
    return np.asarray(history[-steps:], dtype=float)


def engle_ng_bias_test(std_resid: np.ndarray) -> dict:
    """Engle-Ng style sign and size bias test on squared standardized residuals."""
    z = np.asarray(std_resid[:-1], dtype=float)
    neg = (z < 0).astype(float)
    reg = OLS(
        np.asarray(std_resid[1:], dtype=float) ** 2,
        add_constant(np.array([neg, neg * z, (1.0 - neg) * z]).T),
    ).fit(cov_type="HC3")
    joint_p = float(reg.f_test("x1=0,x2=0,x3=0").pvalue)
    return {
        "const": float(reg.params[0]),
        "sign_bias_coef": float(reg.params[1]),
        "sign_bias_p": float(reg.pvalues[1]),
        "neg_size_coef": float(reg.params[2]),
        "neg_size_p": float(reg.pvalues[2]),
        "pos_size_coef": float(reg.params[3]),
        "pos_size_p": float(reg.pvalues[3]),
        "joint_F_p": joint_p,
    }


def interval_metrics(observation: float, predicted: float, variance: float, nu: float | None = None) -> list[float]:
    """Coverage, 95% width, interval score, and QLIKE for a 1-step Student-t/Gaussian interval."""
    z = float(norm.ppf(0.975) if nu is None else student_t.ppf(0.975, nu) * np.sqrt((nu - 2) / nu))
    hw = z * float(np.sqrt(variance))
    d = abs(float(observation) - float(predicted))
    score = 2 * hw + 40.0 * max(0.0, d - hw)
    return [float(d <= hw), 2 * hw, score, float(np.log(variance) + (d ** 2) / variance)]


# -----------------------------------------------------------------------------
# 3. Joint ARMA(p,q)-GARCH(1,1) MLE (VIX log levels)
# -----------------------------------------------------------------------------
def unpack_arma_garch(raw: np.ndarray, ar: int, ma: int, dyn: bool):
    """Map unconstrained optimizer coordinates to stationary/invertible ARMA-GARCH parameters."""
    mu = float(raw[0])
    ar_coeff = np.tanh(raw[1 : 1 + ar])
    ma_coeff = np.tanh(raw[1 + ar : 1 + ar + ma])
    if ar == 2:
        ar_coeff[0] *= 1.0 - ar_coeff[1]
    if ma == 2:
        ma_coeff[0] *= 1.0 - ma_coeff[1]
    ma_coeff = -ma_coeff
    scale = float(np.exp(raw[1 + ar + ma]))
    if dyn:
        persistence = float(expit(raw[-3]))
        alpha = persistence * float(expit(raw[-2]))
        beta = persistence - alpha
    else:
        alpha, beta = 0.0, 0.0
    nu = 2.05 + float(np.exp(raw[-1]))
    return mu, ar_coeff, ma_coeff, scale, alpha, beta, nu


def nll_and_states_arma_garch(raw: np.ndarray, y: np.ndarray, spec: tuple[int, int, bool], backcast: float):
    """Conditional Student-t negative log-likelihoods and latent residual/variance paths."""
    ar, ma, dyn = spec
    mu, phi, theta, omega, alpha, beta, nu = unpack_arma_garch(raw, ar, ma, dyn)
    eps = lfilter(np.r_[1.0, -phi], np.r_[1.0, theta], y - mu)
    if dyn:
        h, _ = lfilter(
            [1.0],
            [1.0, -beta],
            omega + alpha * np.r_[backcast, eps[:-1] ** 2],
            zi=[beta * backcast],
        )
    else:
        h = np.full(len(y), omega)
    nll = (
        gammaln(nu / 2)
        - gammaln((nu + 1) / 2)
        + 0.5 * np.log(np.pi * (nu - 2) * h)
        + (nu + 1) / 2 * np.log1p(eps ** 2 / ((nu - 2) * h))
    )
    return nll, eps, h


def fit_arma_garch(
    y: np.ndarray,
    spec: tuple[int, int, bool],
    burn: int = 25,
    previous: np.ndarray | None = None,
    extra: bool = False,
):
    """Joint conditional MLE for Student-t ARMA(p,q)-GARCH(1,1) (or iid-t)."""
    arr = np.asarray(y, dtype=float)
    ar, ma, dyn = spec
    slope, intercept = np.polyfit(arr[:-1], arr[1:], 1)
    base_resid = arr[1:] - intercept - slope * arr[:-1]
    w = 0.94 ** np.arange(min(75, len(base_resid)))
    backcast = float(np.average(base_resid[: len(w)] ** 2, weights=w))
    a1 = float(np.arctanh(np.clip(slope, -0.98, 0.98)))
    mean = [float(np.mean(arr)), a1] + ([0.0] if ar == 2 else []) + [0.0] * ma
    vx = [float(np.log(np.mean(base_resid ** 2) * (0.12 if dyn else 1.0)))]
    z = [1.7, -1.25] if dyn else []
    default = np.array(mean + vx + z + [1.0], dtype=float)

    starts = [previous, default] if previous is not None else [default]
    if ma and extra:
        alt = default.copy()
        alt[1:5] = [3.2, -1.0, 1.4, 0.0]
        starts.append(alt)

    bounds = (
        [(-120.0, 120.0)]
        + [(-4.5, 4.5)] * (ar + ma)
        + [(-7.0, 9.0)]
        + ([(-6.0, 7.0), (-7.0, 7.0)] if dyn else [])
        + [(-3.0, 5.0)]
    )

    def obj(p):
        return float(nll_and_states_arma_garch(p, arr, spec, backcast)[0][burn:].mean())

    outcomes = []
    last_opt = None
    for start in starts:
        opt = minimize(
            obj,
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 600, "ftol": 1e-12, "gtol": 1e-7, "maxls": 50},
        )
        last_opt = opt
        if opt.success:
            outcomes.append(opt)
            if previous is not None and not extra:
                break
    if not outcomes:
        msg = last_opt.message if last_opt is not None else "no optimization run"
        raise RuntimeError(f"ARMA-GARCH optimization failed for {spec}: {msg}")

    best = min(outcomes, key=lambda q: q.fun)
    raw = best.x
    nll, eps, h = nll_and_states_arma_garch(raw, arr, spec, backcast)
    if not (np.isfinite(nll).all() and np.min(h) > 0):
        raise RuntimeError("Invalid likelihood or variance in ARMA-GARCH fit.")
    return raw, nll, eps, h, backcast


def forecast_arma_garch(
    y: np.ndarray,
    fit,
    spec: tuple[int, int, bool],
    rng: np.random.Generator,
    steps: int = config.MAX_HORIZON,
    paths: int = 20000,
):
    """Multi-step point forecasts and simulated Student-t 95% intervals (exact at step 1)."""
    raw, _, e, h, _ = fit
    ar_n, ma_n, dyn = spec
    mu, ar, ma, om, a, b, nu = unpack_arma_garch(raw, ar_n, ma_n, dyn)

    yy = list(np.asarray(y, dtype=float))
    tr = list(np.asarray(e, dtype=float))
    means = []
    for _ in range(steps):
        v = mu + float(ar @ (np.array(yy[-len(ar) :][::-1]) - mu))
        if len(ma):
            v += float(ma @ np.array(tr[-len(ma) :][::-1]))
        means.append(v)
        yy.append(v)
        tr.append(0.0)
    means_arr = np.asarray(means, dtype=float)

    inov = np.empty((paths, steps), dtype=float)
    ht = float(om + a * e[-1] ** 2 + b * h[-1])
    if ht <= 0.0:
        raise RuntimeError("Forecast variance must be positive.")
    for j in range(steps):
        inov[:, j] = np.sqrt(ht * (nu - 2) / nu) * rng.standard_t(nu, paths)
        ht = om + a * inov[:, j] ** 2 + b * ht

    psi = arma2ma(np.r_[1.0, -ar], np.r_[1.0, ma], lags=steps)
    sim = lfilter(psi, [1.0], inov, axis=1) + means_arr
    lo, hi = np.quantile(sim, [0.025, 0.975], axis=0)
    hw1 = float(student_t.ppf(0.975, nu) * np.sqrt((om + a * e[-1] ** 2 + b * h[-1]) * (nu - 2) / nu))
    lo[0], hi[0] = means_arr[0] - hw1, means_arr[0] + hw1
    return means_arr, lo, hi


def one_step_arma_garch(y: np.ndarray, fit, spec: tuple[int, int, bool]) -> tuple[float, float]:
    """Exact 1-step-ahead conditional mean and variance in scaled units."""
    raw, _, e, h, _ = fit
    ar_n, ma_n, dyn = spec
    mu, ar, ma, om, a, b, _ = unpack_arma_garch(raw, ar_n, ma_n, dyn)
    point = mu + float(ar @ (y[-len(ar) :][::-1] - mu))
    if len(ma):
        point += float(ma @ e[-len(ma) :][::-1])
    variance = float(om + a * e[-1] ** 2 + b * h[-1])
    return point, variance


def summarize_arma_garch(
    name: str,
    fit,
    spec: tuple[int, int, bool],
    y: np.ndarray,
    burn: int = 25,
    center_log: float = 3.0,
    scale: float = 100.0,
) -> tuple[dict, pd.DataFrame]:
    """Diagnostics and log-unit parameter table (with robust sandwich SEs for dynamic fits)."""
    raw, nll, e, h, bc = fit
    ar_n, ma_n, dyn = spec
    mu, acoef, mcoef, om, a, b, nu = unpack_arma_garch(raw, ar_n, ma_n, dyn)
    k = len(raw)
    total_nll = float(np.sum(nll[burn:]))
    n_eff = len(y) - burn
    z = e[burn:] / np.sqrt(h[burn:])
    lb_z = ljung_box_pvalues(z, df=ar_n + ma_n)
    lb_z2 = ljung_box_pvalues(z * z)
    arch_p = float(het_arch(z, nlags=10, ddof=ar_n + ma_n)[1])

    summary = {
        "model": name,
        "n_eff": n_eff,
        "burn": burn,
        "k": k,
        "loglik": -total_nll,
        "AIC": 2 * total_nll + 2 * k,
        "BIC": 2 * total_nll + k * np.log(n_eff),
        "persistence": a + b,
        "LB_z_K5": lb_z[0],
        "LB_z_K10": lb_z[1],
        "LB_z_K20": lb_z[2],
        "LB_z2_K5": lb_z2[0],
        "LB_z2_K10": lb_z2[1],
        "LB_z2_K20": lb_z2[2],
        "ARCH_LM10_p": arch_p,
    }

    param_names = (
        ["mu_log"]
        + [f"ar.L{i}" for i in range(1, ar_n + 1)]
        + [f"ma.L{i}" for i in range(1, ma_n + 1)]
        + ["omega", "alpha", "beta", "nu"]
    )

    def natural(p):
        m, p1, p2, o, aa, bb, d = unpack_arma_garch(p, ar_n, ma_n, dyn)
        return np.r_[center_log + m / scale, p1, p2, o / (scale ** 2), aa, bb, d]

    est = natural(raw)
    if dyn:
        def fn(x):
            return nll_and_states_arma_garch(x, y, spec, bc)[0][burn:]

        s = approx_fprime(raw, fn, centered=True)
        inv = np.linalg.inv(approx_hess3(raw, lambda x: fn(x).sum()))
        j = approx_fprime(raw, natural, centered=True)
        se = np.sqrt(np.diag(j @ inv @ s.T @ s @ inv @ j.T))
        pvals = 2 * norm.sf(np.abs(est / se))
    else:
        se = np.full(len(est), np.nan)
        pvals = np.full(len(est), np.nan)

    coef_df = pd.DataFrame(
        {"estimate": est, "robust_se": se, "p_value": pvals},
        index=pd.Index(param_names, name="parameter"),
    )
    return summary, coef_df
