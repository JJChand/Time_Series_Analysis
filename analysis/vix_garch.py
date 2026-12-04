# %% [markdown]
# # VIX (log level): HAR & GARCH(1,1) extensions
# Run from the repository root with `python analysis/vix_garch.py`.
# Reads the frozen repository snapshots via `tsa.data.load_snapshot`.

# %% Setup
import sys
from pathlib import Path

if "__file__" in globals():
    ROOT = Path(__file__).resolve().parents[1]
else:
    ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima.model import ARIMA

from tsa import config, data, garch, transforms

SERIES = "vix"
FIG = config.FIG_DIR / SERIES
TAB = config.TABLE_DIR / SERIES
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# %% Step 1: load frozen VIX snapshot, align with S&P 500, and split hold-out
snapshot = data.load_snapshot(SERIES)
df = snapshot.loc[config.START_DATE:config.END_DATE]
sp = data.load_snapshot("sp500").loc[config.START_DATE:config.END_DATE]
if not df.index.equals(sp.index) or len(df) != config.VIX_EXPECTED_SESSIONS:
    raise ValueError("VIX snapshot dates do not match expected S&P 500 trading days.")

log_vix = transforms.log_level(df["close"], "log_vix")
y_train_log, y_test_log = data.split_holdout(log_vix)
if not y_test_log.index.equals(pd.DatetimeIndex(config.VIX_HOLDOUT_DATES)):
    raise ValueError(f"Unexpected hold-out dates: {list(y_test_log.index.date)}")

dates_test = y_test_log.index
train_log = y_train_log.to_numpy()
test_log = y_test_log.to_numpy()

# %% Part A: Two-stage residual GARCH diagnostics, Engle-Ng test, and HAR(1,5,22)
arma22 = ARIMA(train_log, order=(2, 0, 2), trend="c").fit()
if not arma22.mle_retvals["converged"]:
    raise RuntimeError("ARIMA(2,0,2) baseline did not converge.")

ar1 = garch.fit_har(train_log, [1])
har = garch.fit_har(train_log, [1, 5, 22])
rob_har = har.get_robustcov_results(cov_type="HAC", maxlags=5)
har_coef_df = pd.DataFrame(
    {"coef": rob_har.params, "hac_se": rob_har.bse, "p_value": rob_har.pvalues},
    index=pd.Index(["const", "daily", "weekly", "monthly"], name="term"),
)
har_coef_df.to_csv(TAB / "12_har_coefficients.csv")

two_stage_rows = []
bias_rows = []
for name, residual, mean_df in [
    ("ARMA(2,0,2) two-stage GARCH", arma22.resid, 4),
    ("AR(1) two-stage GARCH", ar1.resid, 1),
]:
    fit_2s = garch.fit_vol(100.0 * residual, fixed_mu=True)
    iid_2s = garch.fit_vol(100.0 * residual, fixed_mu=True, dynamic=False)
    p, _, e, h, nll = fit_2s
    std = e / np.sqrt(h)
    lb_raw_sq = garch.ljung_box_pvalues(e ** 2)
    lb_std_sq = garch.ljung_box_pvalues(std ** 2)
    two_stage_rows.append(
        {
            "model": name,
            "n": len(e),
            "omega": float(p[1]),
            "alpha": float(p[2]),
            "beta": float(p[3]),
            "nu": float(p[4]),
            "persistence": float(p[2] + p[3]),
            "AIC_garch": float(2 * np.sum(nll(p)) + 8),
            "AIC_iid_t": float(2 * np.sum(iid_2s[-1](iid_2s[0])) + 4),
            "LB_raw_sq_K5": lb_raw_sq[0],
            "LB_raw_sq_K10": lb_raw_sq[1],
            "LB_raw_sq_K20": lb_raw_sq[2],
            "LB_std_sq_K5": lb_std_sq[0],
            "LB_std_sq_K10": lb_std_sq[1],
            "LB_std_sq_K20": lb_std_sq[2],
            "ARCH_LM10_p": float(het_arch(std, nlags=10, ddof=mean_df)[1]),
        }
    )
    bias_rows.append({"model": name, **garch.engle_ng_bias_test(std)})

pd.DataFrame(two_stage_rows).set_index("model").to_csv(TAB / "12_garch_twostage_diagnostics.csv")
pd.DataFrame(bias_rows).set_index("model").to_csv(TAB / "12_engle_ng_bias.csv")


def _interval_models(mean_pred: np.ndarray, y_obs: np.ndarray):
    err = (y_obs - mean_pred) * 100.0
    g_fit = garch.fit_vol(err, fixed_mu=True)
    c_fit = garch.fit_vol(err, fixed_mu=True, dynamic=False)
    gp, _, ge, gh, _ = g_fit
    variance = float(gp[1] + gp[2] * ge[-1] ** 2 + gp[3] * gh[-1])
    return [
        (variance / 1e4, float(gp[-1])),
        (float(c_fit[0][1]) / 1e4, float(c_fit[0][-1])),
        (float(np.mean(err ** 2)) / 1e4, None),
    ]


def _evaluate_har_window(origins: list[int], window_name: str) -> list[dict]:
    errs = {k: [] for k in ("AR1", "HAR", "RW")}
    second = {k: [] for k in ("AR1-GARCH t", "AR1 iid t", "AR1 iid Gaussian")}
    for end in origins:
        past, observed = log_vix.to_numpy()[:end], log_vix.to_numpy()[end : end + config.MAX_HORIZON]
        arfit = garch.fit_har(past, [1])
        fc = [
            garch.forecast_har(past, arfit, [1]),
            garch.forecast_har(past, garch.fit_har(past, [1, 5, 22]), [1, 5, 22]),
            np.repeat(past[-1], config.MAX_HORIZON),
        ]
        for key, pred in zip(errs, fc):
            errs[key].append(observed - pred)
        for key, (var, df_t) in zip(second, _interval_models(arfit.fittedvalues, past[1:])):
            second[key].append(garch.interval_metrics(observed[0], fc[0][0], var, df_t))

    rows = []
    for key, err_list in errs.items():
        err_arr = np.asarray(err_list)
        for h_idx in range(config.MAX_HORIZON):
            rows.append(
                {
                    "window": window_name,
                    "n_origins": len(origins),
                    "model": key,
                    "horizon": h_idx + 1,
                    "rmse": float(np.sqrt(np.mean(err_arr[:, h_idx] ** 2))),
                    "mae": float(np.mean(np.abs(err_arr[:, h_idx]))),
                }
            )
    return rows


orig_60 = list(range(len(train_log) - config.ROLLING_ORIGINS - config.MAX_HORIZON + 1, len(train_log) - config.MAX_HORIZON + 1))
historic_2025 = list(np.flatnonzero((df.index >= "2025-01-01") & (df.index < "2026-01-01"))[:-4])
har_eval_df = pd.DataFrame(
    _evaluate_har_window(orig_60, "original_60") + _evaluate_har_window(historic_2025, "2025_sensitivity")
)
har_eval_df.to_csv(TAB / "12_har_rolling_comparison.csv", index=False)

# %% Part B: Joint conditional MLE for AR(1)/ARMA(2,2)-GARCH(1,1) vs iid-t
y_scaled = 100.0 * (log_vix.to_numpy() - 3.0)
train_scaled, test_scaled = y_scaled[:-config.HOLDOUT], y_scaled[-config.HOLDOUT:]
BURN = 25

joint_specs = {
    "AR1 iid t": (1, 0, False),
    "AR1 GARCH t": (1, 0, True),
    "ARMA22 iid t": (2, 2, False),
    "ARMA22 GARCH t": (2, 2, True),
}

full_models = {name: garch.fit_arma_garch(train_scaled, spec, burn=BURN, extra=True) for name, spec in joint_specs.items()}
joint_summaries = []
joint_coefs = {}
for name, spec in joint_specs.items():
    row, coef_df = garch.summarize_arma_garch(name, full_models[name], spec, train_scaled, burn=BURN)
    joint_summaries.append(row)
    joint_coefs[name] = coef_df

joint_models_df = pd.DataFrame(joint_summaries).set_index("model")
joint_models_df.to_csv(TAB / "12_garch_joint_models.csv")
pd.concat(joint_coefs, names=["model", "parameter"]).to_csv(TAB / "12_garch_joint_coefficients.csv")
print(joint_models_df[["n_eff", "k", "AIC", "BIC", "persistence", "LB_z_K10", "LB_z2_K10", "ARCH_LM10_p"]].to_string())

# Burn-in sensitivity check (15, 25, 40) on ARMA(2,2)-GARCH(1,1)
burn_rows = []
for cut in (15, 25, 40):
    g_cut = garch.fit_arma_garch(train_scaled, joint_specs["ARMA22 GARCH t"], burn=cut, extra=True)
    c_cut = garch.fit_arma_garch(train_scaled, joint_specs["ARMA22 iid t"], burn=cut, extra=True)
    _, ar_c, ma_c, om_c, a_c, b_c, nu_c = garch.unpack_arma_garch(g_cut[0], 2, 2, True)
    _, var_c = garch.one_step_arma_garch(train_scaled, g_cut, joint_specs["ARMA22 GARCH t"])
    abs_z = np.abs(g_cut[2][cut:]) / np.sqrt(g_cut[3][cut:])
    burn_rows.append(
        {
            "burn": cut,
            "max_ar_root_modulus": float(np.max(np.abs(np.roots(np.r_[1.0, -ar_c])))),
            "max_ma_root_modulus": float(np.max(np.abs(np.roots(np.r_[1.0, ma_c])))),
            "persistence": float(a_c + b_c),
            "nu": float(nu_c),
            "aic_gain_vs_iid_t": float(2.0 * np.sum((c_cut[1] - g_cut[1])[cut:]) - 4.0),
            "one_step_log_sigma": float(np.sqrt(var_c) / 100.0),
            "abs_z_LB10_p": float(acorr_ljungbox(abs_z, lags=[10]).lb_pvalue.iloc[0]),
        }
    )
pd.DataFrame(burn_rows).set_index("burn").to_csv(TAB / "12_garch_burn_sensitivity.csv")

# %% Step 3: Five-session hold-out forecasts and accuracy
def _quality(actual: np.ndarray, point: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    squared = ((actual - point) / 100.0) ** 2
    absolute = np.abs(actual - point) / 100.0
    width = (hi - lo) / 100.0
    coverage = (actual >= lo) & (actual <= hi)
    score = width + 40.0 * np.maximum.reduce([np.zeros(len(actual)), lo - actual, actual - hi]) / 100.0
    return np.array([squared, absolute, width, coverage, score])


arma22_scaled = ARIMA(train_scaled, order=(2, 0, 2), trend="c").fit()
base_fc = arma22_scaled.get_forecast(steps=config.HOLDOUT)
base_ci = np.asarray(base_fc.conf_int())
orig_q = _quality(test_scaled, np.asarray(base_fc.predicted_mean), base_ci[:, 0], base_ci[:, 1]).mean(axis=1)

holdout_accuracy_rows = [
    {
        "model": "Gaussian ARMA(2,2) (fixed variance)",
        "rmse_log": float(np.sqrt(orig_q[0])),
        "mae_log": float(orig_q[1]),
        "width_95_log": float(orig_q[2]),
        "coverage_95": float(orig_q[3]),
        "interval_score_95": float(orig_q[4]),
    },
    {
        "model": "Random walk (last log VIX)",
        "rmse_log": float(np.sqrt(np.mean(((test_scaled - train_scaled[-1]) / 100.0) ** 2))),
        "mae_log": float(np.mean(np.abs((test_scaled - train_scaled[-1]) / 100.0))),
        "width_95_log": np.nan,
        "coverage_95": np.nan,
        "interval_score_95": np.nan,
    },
]

holdout_path_frames = {}
for name, spec in joint_specs.items():
    m_fc, lo_fc, hi_fc = garch.forecast_arma_garch(
        train_scaled,
        full_models[name],
        spec,
        np.random.default_rng(4601),
        steps=config.HOLDOUT,
        paths=100000,
    )
    q_m = _quality(test_scaled, m_fc, lo_fc, hi_fc).mean(axis=1)
    holdout_accuracy_rows.append(
        {
            "model": name,
            "rmse_log": float(np.sqrt(q_m[0])),
            "mae_log": float(q_m[1]),
            "width_95_log": float(q_m[2]),
            "coverage_95": float(q_m[3]),
            "interval_score_95": float(q_m[4]),
        }
    )
    holdout_path_frames[name] = pd.DataFrame(
        {
            "actual_vix": np.exp(3.0 + test_scaled / 100.0),
            "median_vix": np.exp(3.0 + m_fc / 100.0),
            "lower95_vix": np.exp(3.0 + lo_fc / 100.0),
            "upper95_vix": np.exp(3.0 + hi_fc / 100.0),
        },
        index=dates_test,
    )

pd.DataFrame(holdout_accuracy_rows).set_index("model").to_csv(TAB / "12_garch_holdout_accuracy.csv")
pd.concat(holdout_path_frames, names=["model", "date"]).to_csv(TAB / "12_garch_holdout_forecast.csv")

# %% Step 4: 60-origin rolling evaluation (interval score, RMSE, and same-target QLIKE)
origins = list(range(len(train_scaled) - config.ROLLING_ORIGINS - config.MAX_HORIZON + 1, len(train_scaled) - config.MAX_HORIZON + 1))
rolling_scores = {name: [] for name in joint_specs}
last_params = {}
for stop in origins:
    training_sub = train_scaled[:stop]
    future_sub = train_scaled[stop : stop + config.MAX_HORIZON]
    for name, spec in joint_specs.items():
        res_sub = garch.fit_arma_garch(training_sub, spec, burn=BURN, previous=last_params.get(name), extra=last_params.get(name) is None)
        last_params[name] = res_sub[0]
        fc_sub = garch.forecast_arma_garch(
            training_sub,
            res_sub,
            spec,
            np.random.default_rng(4601 + stop),
            steps=config.MAX_HORIZON,
            paths=12000,
        )
        rolling_scores[name].append(_quality(future_sub, *fc_sub))

rolling_summary_rows = []
for name, sc_list in rolling_scores.items():
    sc_arr = np.asarray(sc_list)
    assert len(sc_arr) == config.ROLLING_ORIGINS
    mean_sc = np.mean(sc_arr, axis=0)
    for h_idx in range(config.MAX_HORIZON):
        rolling_summary_rows.append(
            {
                "model": name,
                "horizon": h_idx + 1,
                "rmse_log": float(np.sqrt(mean_sc[0, h_idx])),
                "mae_log": float(mean_sc[1, h_idx]),
                "width_95_log": float(mean_sc[2, h_idx]),
                "coverage_95": float(mean_sc[3, h_idx]),
                "interval_score_95": float(mean_sc[4, h_idx]),
            }
        )
pd.DataFrame(rolling_summary_rows).to_csv(TAB / "12_garch_rolling_60.csv", index=False)

ci_rows = []
for order_name in ("AR1", "ARMA22"):
    improvements = np.asarray(rolling_scores[order_name + " iid t"]) - np.asarray(rolling_scores[order_name + " GARCH t"])
    for h_idx in (0, 4):
        for metric_name, ix in (("squared_forecast_error", 0), ("interval_score_95", 4)):
            mean_imp, ci_lo, ci_hi = garch.hac_mean_ci(improvements[:, ix, h_idx], maxlags=max(3, h_idx))
            ci_rows.append(
                {
                    "order": order_name,
                    "metric": metric_name,
                    "horizon": h_idx + 1,
                    "mean_improvement": mean_imp,
                    "hac_95_ci_lower": ci_lo,
                    "hac_95_ci_upper": ci_hi,
                }
            )

# Same-target 1-step QLIKE comparison (common realized variance proxy from iid-t mean forecast)
qlike_scores = {"AR1": [], "ARMA22": []}
last_q = {}
for stop in origins:
    curr, future_1 = train_scaled[:stop], train_scaled[stop]
    for order_name in qlike_scores:
        var_and_mean = []
        for form in ("iid t", "GARCH t"):
            m_name = f"{order_name} {form}"
            spec = joint_specs[m_name]
            res_q = garch.fit_arma_garch(curr, spec, burn=BURN, previous=last_q.get(m_name), extra=(stop % 10 == 0))
            last_q[m_name] = res_q[0]
            var_and_mean.append(garch.one_step_arma_garch(curr, res_q, spec))
        (fixed_point, fixed_var), (_, g_var) = var_and_mean
        proxy = (future_1 - fixed_point) ** 2
        qlike_scores[order_name].append([np.log(v / 10000.0) + proxy / v for v in (fixed_var, g_var)])

for order_name, q_list in qlike_scores.items():
    q_arr = np.asarray(q_list)
    mean_imp, ci_lo, ci_hi = garch.hac_mean_ci(q_arr[:, 0] - q_arr[:, 1], maxlags=3)
    ci_rows.append(
        {
            "order": order_name,
            "metric": "same_target_qlike_1step",
            "horizon": 1,
            "mean_improvement": mean_imp,
            "hac_95_ci_lower": ci_lo,
            "hac_95_ci_upper": ci_hi,
        }
    )

pd.DataFrame(ci_rows).to_csv(TAB / "12_garch_rolling_ci.csv", index=False)

# %% Step 5: Figures
arma_garch_fit = full_models["ARMA22 GARCH t"]
cond_sigma_vix = pd.Series(np.sqrt(arma_garch_fit[3][BURN:]) / 100.0, index=y_train_log.index[BURN:])
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(cond_sigma_vix.index, cond_sigma_vix.to_numpy(), color="tab:blue", lw=1.0, label="ARMA(2,2)-GARCH(1,1) conditional SD (log scale)")
ax.set(title="log VIX innovations: Student-t ARMA(2,2)-GARCH(1,1) conditional volatility", ylabel="ln(VIX) SD")
ax.legend(fontsize=8, loc="upper left")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "12_garch_volatility.png", dpi=150)

garch_hold = holdout_path_frames["ARMA22 GARCH t"]
hist_vix = df.loc[: y_train_log.index[-1], "close"].iloc[-14:]
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(hist_vix.index, hist_vix.to_numpy(), lw=0.9, label="training VIX close")
ax.plot(garch_hold.index, garch_hold["actual_vix"], "o-", color="black", label="true (held out)")
ax.plot(garch_hold.index, garch_hold["median_vix"], "s--", color="tab:red", label="ARMA(2,2)-GARCH(1,1) median")
ax.fill_between(garch_hold.index, garch_hold["lower95_vix"], garch_hold["upper95_vix"], color="tab:red", alpha=0.15, label="95% Student-t interval")
ax.axvline(hist_vix.index[-1], color="0.55", lw=0.8, ls="--")
ax.set(title="VIX: five-session ARMA(2,2)-GARCH(1,1) forecast", ylabel="VIX level")
ax.legend(fontsize=8, loc="best")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "12_garch_forecast.png", dpi=150)
plt.close("all")
