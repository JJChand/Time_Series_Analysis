# %% [markdown]
# # S&P 500 daily log returns: Box–Jenkins analysis
# Run from the repository root with `python analysis/sp500.py` or cell by cell.
# Read the interpretation in reports/sp500.md.

# %% Setup
import sys
from pathlib import Path

if "__file__" in globals():
    ROOT = Path(__file__).resolve().parents[1]
else:  # interactive window: cwd may be the repo root or analysis/
    ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.stattools import acf, pacf

from tsa import config, data, diagnostics, forecast, influence, models, plots, stationarity, transforms

SERIES = "sp500"
FIG = config.FIG_DIR / SERIES
TAB = config.TABLE_DIR / SERIES
TAB.mkdir(parents=True, exist_ok=True)
NAIVE = "zero"  # Random walk in log index level.

# %% Step 1: price index, sample coverage and hold-out split
snapshot = data.load_snapshot(SERIES)
df = snapshot.loc[config.START_DATE:config.END_DATE]
if (len(df) != config.SP500_EXPECTED_SESSIONS
        or df.index[0] != pd.Timestamp(config.START_DATE)
        or df.index[-1] != pd.Timestamp(config.END_DATE)
        or (df.index.dayofweek >= 5).any()):
    raise ValueError(f"Found {len(df)} S&P 500 observations. Expected "
                     f"{config.SP500_EXPECTED_SESSIONS} weekday sessions from "
                     f"{config.START_DATE} to {config.END_DATE} inclusive.")

close = df["close"].rename("S&P 500 close")
y = transforms.log_return(close)
y_train, y_test = data.split_holdout(y)
if not y_test.index.equals(pd.DatetimeIndex(config.SP500_HOLDOUT_DATES)):
    raise ValueError(f"Unexpected hold-out dates: {list(y_test.index.date)}")
train_close = close.loc[:y_train.index[-1]]
print(f"{len(df)} sessions, {len(y_train)} training returns, hold-out dates: {list(y_test.index.date)}")

profile = df.groupby(df.index.year).agg(
    sessions=("close", "size"), first_close=("close", "first"), last_close=("close", "last"),
)
profile.index.name = "year"
profile.to_csv(TAB / "01_sample_coverage.csv")
pd.DataFrame({
    "all_returns": y.describe(),
    "training_returns": y_train.describe(),
}).to_csv(TAB / "01_return_summary.csv")

# %% Steps 2–3: plot the series and test transformations on the training data
plots.time_plot(close, "S&P 500 daily close", "Index points", path=FIG / "01_price.png")
plots.time_plot(y, "S&P 500 daily log return", "%", path=FIG / "03_log_return.png")
lam = stationarity.boxcox_lambda(train_close)
pd.Series({"Box_Cox_lambda": lam}, name="estimate").to_csv(TAB / "02_boxcox.csv")
log_price = transforms.log_level(train_close, "log_price")
stationarity.stationarity_table({"price": train_close, "log price": log_price}).to_csv(
    TAB / "02_stationarity_log_price.csv")
stationarity.stationarity_table({"log return": y_train}).to_csv(TAB / "03_stationarity_log_return.csv")

# %% Step 4: identify low-order models from sample ACF and PACF
plots.acf_pacf(y_train, "S&P 500 log return", path=FIG / "04_acf_pacf.png")
pd.DataFrame({
    "ACF": acf(y_train, nlags=config.ACF_LAGS),
    "PACF": pacf(y_train, nlags=config.ACF_LAGS, method="ywm"),
}).rename_axis("lag").to_csv(TAB / "04_acf_pacf.csv")

# Compare a constant-mean benchmark, pure AR and MA terms around the lag-3
# feature, and two mixed alternatives. The return series is already differenced.
CANDIDATES = ([(0, 0, 0), (1, 0, 1), (2, 0, 2)]
              + [(k, 0, 0) for k in range(1, 5)]
              + [(0, 0, k) for k in range(1, 5)])


def chosen_order(table):
    name = models.select_by_aic(table)
    if name is None:
        raise RuntimeError("No converged candidate passed the residual Ljung–Box checks.")
    return tuple(int(table.loc[name, term]) for term in "pdq")


# %% Steps 5–6: MLE, candidate diagnostics, AIC selection and overfitting checks
table = models.compare_models(y_train, CANDIDATES)
table["mean_adequate"] = table.apply(models.is_adequate, axis=1)
table.to_csv(TAB / "05_candidate_models.csv")
order = chosen_order(table)
res = models.fit_arima(y_train, order)
print(f"Selected ARIMA{order} on returns (lowest AIC among converged, mean-adequate fits)")
models.coef_table(res).to_csv(TAB / "06_chosen_coefficients.csv")
models.overfit_check(y_train, order).to_csv(TAB / "05c_overfit_check.csv")

resid = models.residuals(res)
lb = diagnostics.ljung_box(resid, model_df=order[0] + order[2])
ml = diagnostics.mcleod_li(resid)
pd.concat({"Ljung_Box": lb, "McLeod_Li": ml}, names=["test"]).to_csv(
    TAB / "06_residual_diagnostics.csv")
plots.acf_pacf((resid - resid.mean()) ** 2, "squared residuals",
               path=FIG / "05_sq_resid_acf_pacf.png")

# %% Step 7: five-session forecast, fixed origin, 95% prediction intervals
fc = forecast.model_forecast(res, steps=len(y_test))
naive = forecast.naive_forecast(y_train, steps=len(y_test), method=NAIVE)
hold = forecast.holdout_table(fc, y_test, naive)
hold.to_csv(TAB / "07_holdout_forecast.csv")
forecast.accuracy(hold).rename("value").to_csv(TAB / "07_holdout_accuracy.csv")
plots.forecast_plot(y_train, y_test, hold, "S&P 500 log return: five-session forecast", tail=14, ylabel="%",
                    path=FIG / "07_forecast.png")

# Freeze the chronological rolling order at the first origin. Also evaluate the
# final hold-out model retrospectively when the two order choices differ.
first_size = forecast.rolling_training_sizes(len(y_train)).start
rolling_order = chosen_order(models.compare_models(y_train.iloc[:first_size], CANDIDATES))
rolling_runs = {"fixed_at_first_origin": rolling_order}
if rolling_order != order:
    rolling_runs["final_order_retrospective"] = order
rolling_errors, rolling_metrics = {}, {}
for run, run_order in rolling_runs.items():
    errors, summary = forecast.rolling_origin(y_train, run_order, naive_method=NAIVE)
    rolling_errors[run] = errors.assign(model=f"ARIMA{run_order}")
    rolling_metrics[run] = summary.assign(model=f"ARIMA{run_order}")
pd.concat(rolling_errors, names=["evaluation"]).droplevel(1).to_csv(TAB / "07_rolling_errors.csv")
pd.concat(rolling_metrics, names=["evaluation", "h"]).to_csv(TAB / "07_rolling_origin.csv")

# %% Step 8: sensitivity to the sample start
windows = []
coefficients = {}
history = snapshot
try:
    supplement = data.load_snapshot(config.SP500_ROBUSTNESS_SUPPLEMENT)
except FileNotFoundError:
    pass
else:
    extra = supplement.loc[supplement.index.difference(snapshot.index)]
    history = pd.concat([extra, snapshot], verify_integrity=True).sort_index()
for start in (config.START_DATE, *config.SP500_ROBUSTNESS_WINDOWS):
    if pd.Timestamp(start).year < history.index[0].year:
        windows.append({"requested_start": start, "status": "historical coverage unavailable"})
        continue
    window = transforms.log_return(history.loc[start:y_train.index[-1], "close"])
    comparisons = table if start == config.START_DATE else models.compare_models(window, CANDIDATES)
    fixed = res if start == config.START_DATE else models.fit_arima(window, order)
    coefficients[start] = models.coef_table(fixed)
    windows.append({
        "requested_start": start, "status": "fitted", "returns": len(window),
        "first_return": window.index[0].date(), "last_return": window.index[-1].date(),
        "reselected_order": str(chosen_order(comparisons)), "fixed_order": str(order),
        "fixed_order_converged": models.has_converged(fixed),
        **diagnostics.adequacy_row(models.residuals(fixed), order[0], order[2], config.LJUNG_BOX_LAGS),
    })
pd.DataFrame(windows).to_csv(TAB / "08_robustness_windows.csv", index=False)
pd.concat(coefficients, names=["requested_start", "parameter"]).to_csv(
    TAB / "08_robustness_coefficients.csv")

# %% S&P 500-only volatility extension
rv = transforms.parkinson_vol_annualized(df["high"], df["low"])
plots.time_plot(rv, "S&P 500 Parkinson volatility (annualized)", "%", path=FIG / "09_parkinson_vol.png")
rv.to_frame().to_csv(TAB / "09_parkinson_vol.csv")
rv.describe().rename("annualized_pct").to_csv(TAB / "09_parkinson_summary.csv")

# %% Influence check: is the lag-3 feature behind the selected model real?
# Four tests, decided in advance (README 5.3). The feature counts as real only
# if it survives ALL of them:
#   T1 no single episode builds it        T2 significant with variance-robust errors
#   T3 survives pulse dummies for extreme days   T4 improves out-of-sample forecasts
K = config.SP500_FEATURE_LAG
band_usual = 1.96 / len(y_train) ** 0.5

# T1: which pairs of days build rho_K, and does it survive without each month?
contrib = influence.contributions(y_train, K)
contrib.head(10).to_csv(TAB / "10a_top_contributions.csv", index=False)
loo = influence.leave_one_month_out(y_train, K)
loo.to_csv(TAB / "10a_leave_one_month_out.csv")
rho_K = float(contrib["contribution"].sum())
worst_month = (loo - rho_K).abs().idxmax()
plots.month_influence_plot(loo, rho_K, band_usual,
                           f"S&P 500: lag-{K} autocorrelation with each month removed",
                           path=FIG / "10a_leave_one_month_out.png")

# T2: usual vs variance-robust significance (single lags and joint test)
racf = influence.robust_acf(y_train)
racf.to_csv(TAB / "10b_robust_acf.csv")
plots.robust_acf_plot(racf, "S&P 500 log return: ACF with usual and robust bands",
                      path=FIG / "10b_robust_acf.png")
joint = pd.concat({
    "Ljung_Box_usual": diagnostics.ljung_box(y_train)["p_value"],
    "portmanteau_robust": influence.robust_portmanteau(y_train)["p_value"],
}, axis=1)
joint.to_csv(TAB / "10b_joint_tests_returns.csv")

# T3: refit with one pulse dummy per extreme day (|robust z| > threshold)
extremes = influence.extreme_dates(y_train)
extremes.to_csv(TAB / "10c_extreme_days.csv")
dummies = influence.pulse_dummies(y_train.index, extremes.index)
feature = next(n for n in (f"ma.L{K}", f"ar.L{K}") if n in res.params.index)
refits = []
for label, exog in [("no dummies", None), (f"{dummies.shape[1]} pulse dummies", dummies)]:
    fit_model = models.fit_arima(y_train, order, exog=exog)
    fit_mean = models.fit_arima(y_train, (0, 0, 0), exog=exog)
    refits.append({
        "specification": label, "parameter": feature,
        "coef": fit_model.params[feature], "p_value": fit_model.pvalues[feature],
        "converged": models.has_converged(fit_model),
        "delta_AIC_vs_constant_mean": fit_model.aic - fit_mean.aic,   # < 0 favours the model
        "delta_BIC_vs_constant_mean": fit_model.bic - fit_mean.bic,
    })
refits = pd.DataFrame(refits).set_index("specification")
refits.to_csv(TAB / "10c_pulse_dummy_refit.csv")

# T4: rolling-origin forecasts, selected order vs constant mean and vs zero (Diebold-Mariano)
model_errors = rolling_errors["final_order_retrospective" if "final_order_retrospective" in rolling_errors
                              else "fixed_at_first_origin"]
mean_errors, mean_summary = forecast.rolling_origin(y_train, (0, 0, 0), naive_method=NAIVE)
mean_summary.to_csv(TAB / "10d_rolling_constant_mean.csv")
dm = pd.concat({
    "vs constant mean": influence.dm_by_horizon(model_errors, mean_errors),
    "vs zero return": influence.dm_by_horizon(model_errors, model_errors, bench_col="naive_error"),
}, names=["comparison"])
dm.to_csv(TAB / "10d_diebold_mariano.csv")

# Verdict table: one row per test, "supports" = evidence FOR a real feature
dm_h1 = dm.loc[("vs constant mean", 1)]
with_dummies = refits.iloc[1]
verdict = pd.DataFrame([
    {"test": "T1 influence", "statistic": f"rho_{K} = {rho_K:.3f}; without {worst_month}: {loo[worst_month]:.3f}",
     "supports_feature": bool(abs(loo[worst_month]) > band_usual)},
    {"test": "T2 robust lag test", "statistic": f"robust p at lag {K} = {racf.loc[K, 'p_robust']:.3f}",
     "supports_feature": bool(racf.loc[K, "p_robust"] < config.ALPHA)},
    {"test": "T2 robust joint test", "statistic": f"min robust p (K=5,10,20) = {joint['portmanteau_robust'].min():.3f}",
     "supports_feature": bool(joint["portmanteau_robust"].min() < config.ALPHA)},
    {"test": "T3 pulse dummies", "statistic": f"{feature} p = {with_dummies['p_value']:.3f}; "
                                              f"dAIC vs mean = {with_dummies['delta_AIC_vs_constant_mean']:+.2f}",
     "supports_feature": bool(with_dummies["p_value"] < config.ALPHA
                              and with_dummies["delta_AIC_vs_constant_mean"] < 0)},
    {"test": "T4 out-of-sample (h=1)", "statistic": f"DM = {dm_h1['DM']:.2f}, p = {dm_h1['p_value']:.3f}",
     "supports_feature": bool(dm_h1["DM"] < 0 and dm_h1["p_value"] < config.ALPHA)},
]).set_index("test")
verdict.to_csv(TAB / "10_verdict.csv")
print(verdict.to_string())
print("Lag-%d feature is %s." % (K, "supported by every test" if verdict["supports_feature"].all()
                                 else "NOT robust: treat returns as white noise with drift"))

plt.close("all")
