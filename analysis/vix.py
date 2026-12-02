# %% [markdown]
# # VIX (log level): Box–Jenkins analysis
# Mirrors analysis/sp500.py step by step, so both series get the same data
# checks, hold-out, tests, benchmarks and influence checks (consistency).
# Run from the repository root with `python analysis/vix.py` or cell by cell.
#
# Main difference from the S&P 500: the VIX is modelled in LOG LEVELS.
# Whether it also needs differencing (d = 1) is decided by a rule stated in
# advance (Steps 2-3), and the other choice is always kept as the alternative.

# %% Setup
import sys
from pathlib import Path

if "__file__" in globals():
    ROOT = Path(__file__).resolve().parents[1]
else:  # interactive window: cwd may be the repo root or analysis/
    ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, pacf

from tsa import config, data, diagnostics, forecast, influence, models, plots, stationarity, transforms

SERIES = "vix"
FIG = config.FIG_DIR / SERIES
TAB = config.TABLE_DIR / SERIES
TAB.mkdir(parents=True, exist_ok=True)
NAIVE = "last"  # Random walk in log VIX: tomorrow = today.

# %% Step 1: VIX level, sample coverage and ONE hold-out split
snapshot = data.load_snapshot(SERIES)
df = snapshot.loc[config.START_DATE:config.END_DATE]
if (len(df) != config.VIX_EXPECTED_SESSIONS
        or df.index[0] != pd.Timestamp(config.START_DATE)
        or df.index[-1] != pd.Timestamp(config.END_DATE)
        or (df.index.dayofweek >= 5).any()):
    raise ValueError(f"Found {len(df)} VIX observations. Expected "
                     f"{config.VIX_EXPECTED_SESSIONS} weekday sessions from "
                     f"{config.START_DATE} to {config.END_DATE} inclusive.")

# Consistency: the VIX must use exactly the S&P 500's trading days.
try:
    sp = data.load_snapshot("sp500").loc[config.START_DATE:config.END_DATE]
except FileNotFoundError:
    sp = None
    print("S&P 500 snapshot not found: skipping the same-days check and the joint view.")
else:
    if not sp.index.equals(df.index):
        only_vix = df.index.difference(sp.index)
        only_sp = sp.index.difference(df.index)
        raise ValueError(f"Trading days differ. Only VIX: {list(only_vix.date)}; only S&P 500: {list(only_sp.date)}")

vix = df["close"].rename("VIX close")          # CLOSE, not HIGH (README 4.1)
y = transforms.log_level(vix, "log_vix")       # the modelled series
y_train, y_test = data.split_holdout(y)        # split ONCE, on the modelled series
if not y_test.index.equals(pd.DatetimeIndex(config.VIX_HOLDOUT_DATES)):
    raise ValueError(f"Unexpected hold-out dates: {list(y_test.index.date)}")
train_vix = vix.loc[:y_train.index[-1]]
print(f"{len(df)} sessions, {len(y_train)} training values, hold-out dates: {list(y_test.index.date)}")

profile = df.groupby(df.index.year).agg(
    sessions=("close", "size"), first_close=("close", "first"), last_close=("close", "last"),
    min_close=("close", "min"), max_close=("close", "max"), mean_close=("close", "mean"),
)
profile.index.name = "year"
profile.to_csv(TAB / "01_sample_coverage.csv")
pd.DataFrame({
    "VIX_all": vix.describe(), "VIX_training": train_vix.describe(),
    "log_VIX_training": y_train.describe(),
}).to_csv(TAB / "01_level_summary.csv")

# %% Steps 2–3: plot, transform, and decide d with a rule stated in advance
plots.time_plot(vix, "VIX daily close", "VIX level", path=FIG / "01_vix.png")
plots.time_plot(y, "log VIX", "ln(VIX)", path=FIG / "03_log_vix.png")
dy_train = y_train.diff().dropna().rename("diff_log_vix")
plots.time_plot(dy_train, "Daily change in log VIX (training)", "Δ ln(VIX)", path=FIG / "03_diff_log_vix.png")

lam = stationarity.boxcox_lambda(train_vix)
pd.Series({"Box_Cox_lambda": lam}, name="estimate").to_csv(TAB / "02_boxcox.csv")
st = stationarity.stationarity_table({"VIX": train_vix, "log VIX": y_train, "diff log VIX": dy_train})
st.to_csv(TAB / "02_stationarity.csv")
print(st)

# Rule: ADF rejecting a unit root in log VIX -> primary family d = 0.
# A KPSS rejection on its own is read as long memory / level shifts, not a unit root.
# The other family is ALWAYS fitted and evaluated as the alternative (steps 5d-e).
adf_p = float(st.loc["log VIX", "ADF_p"])
D_PRIMARY = 0 if adf_p < config.ALPHA else 1
print(f"ADF p = {adf_p:.4g} on log VIX -> primary family d = {D_PRIMARY}, alternative d = {1 - D_PRIMARY}")

# %% Step 4: identify candidates from the ACF / PACF of the level and the difference
plots.acf_pacf(y_train, "log VIX", path=FIG / "04_acf_pacf_level.png")
plots.acf_pacf(dy_train, "Δ log VIX", path=FIG / "04_acf_pacf_diff.png")
pd.DataFrame({
    "ACF_level": acf(y_train, nlags=config.ACF_LAGS),
    "PACF_level": pacf(y_train, nlags=config.ACF_LAGS, method="ywm"),
    "ACF_diff": acf(dy_train, nlags=config.ACF_LAGS),
    "PACF_diff": pacf(dy_train, nlags=config.ACF_LAGS, method="ywm"),
}).rename_axis("lag").to_csv(TAB / "04_acf_pacf.csv")

# Orders are for log VIX itself, so d is explicit. ARIMA(1,1,1) on log VIX is the
# same model as an ARMA(1,1) on Δ log VIX (no constant).
CANDIDATES = {
    0: [(1, 0, 0), (2, 0, 0), (3, 0, 0), (1, 0, 1), (2, 0, 1), (1, 0, 2), (2, 0, 2)],
    1: [(0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1), (2, 1, 1), (1, 1, 2)],
}


def chosen_order(table):
    name = models.select_by_aic(table)
    if name is None:
        raise RuntimeError("No converged candidate passed the residual Ljung–Box checks.")
    return tuple(int(table.loc[name, term]) for term in "pdq")


def pick_order(table):
    """(order, passed_Ljung_Box). Falls back to the lowest-AIC converged fit and
    flags it, so a failed adequacy check is reported (step 5d), not a crash."""
    try:
        return chosen_order(table), True
    except RuntimeError:
        ok = table[table["converged"].eq(True) & np.isfinite(table["AIC"])]
        if ok.empty:
            return None, False
        name = ok["AIC"].idxmin()
        return tuple(int(table.loc[name, term]) for term in "pdq"), False


def order_or_note(table) -> str:
    try:
        return str(chosen_order(table))
    except RuntimeError:
        return "none adequate"


# %% Steps 5–6: MLE, diagnostics, AIC selection WITHIN each d, overfitting checks
# AIC is only comparable between models with the same d (different data vectors).
table = models.compare_models(y_train, CANDIDATES[0] + CANDIDATES[1])
table["mean_adequate"] = table.apply(models.is_adequate, axis=1)
table.to_csv(TAB / "05_candidate_models.csv")
best, adequate = {}, {}
for d in (0, 1):
    best[d], adequate[d] = pick_order(table[table["d"] == d])
if best[D_PRIMARY] is None:
    raise RuntimeError(f"No converged model in the primary family d = {D_PRIMARY}.")
order = best[D_PRIMARY]
alt_order = best[1 - D_PRIMARY]
pd.DataFrame({"order": {k: str(v) for k, v in best.items()}, "passed_Ljung_Box": adequate}).rename_axis(
    "d").assign(role=lambda t: np.where(t.index == D_PRIMARY, "primary", "alternative")).to_csv(
    TAB / "06_selection.csv")
for d in (0, 1):
    if best[d] is not None and not adequate[d]:
        print(f"WARNING d = {d}: no candidate passed Ljung-Box at every K; using the lowest-AIC "
              f"converged model ARIMA{best[d]}. Report this and try alternatives (step 5d).")
print(f"Selected ARIMA{order} on log VIX (primary); alternative: "
      f"{'none' if alt_order is None else f'ARIMA{alt_order}'}")

res = models.fit_arima(y_train, order)
models.coef_table(res).to_csv(TAB / "06_chosen_coefficients.csv")
fits = {"primary": (order, res)}
if alt_order is not None:
    fits["alternative"] = (alt_order, models.fit_arima(y_train, alt_order))
pd.concat({k: models.overfit_check(y_train, o) for k, (o, _) in fits.items()}, names=["model"]).to_csv(
    TAB / "05c_overfit_check.csv")

resid = models.residuals_dated(res, y_train.index)
diag = {}
for k, (o, f) in fits.items():
    r = models.residuals(f)
    diag[(k, "Ljung_Box")] = diagnostics.ljung_box(r, model_df=o[0] + o[2])
    diag[(k, "McLeod_Li")] = diagnostics.mcleod_li(r)
pd.concat(diag, names=["model", "test"]).to_csv(TAB / "06_residual_diagnostics.csv")
plots.acf_pacf((resid - resid.mean()) ** 2, "squared residuals (primary)",
               path=FIG / "05_sq_resid_acf_pacf.png")

# Mean reversion (SQ2): how long until half of a shock is gone, and the long-run level.
persistence = {"model": f"ARIMA{order}", "half_life_days": models.half_life(res, steps=1000)}
if order[1] == 0:
    persistence["long_run_VIX"] = float(np.exp(res.params["const"]))   # exp(mean of log VIX)
    persistence["sum_AR_coefs"] = float(np.sum(res.arparams))
pd.Series(persistence).to_csv(TAB / "06_persistence.csv")
if order[1] == 0:
    psi = pd.Series(models.psi_weights(res, steps=120), name="share of shock remaining")
    plots.time_plot(psi, f"Impulse response of log VIX, ARIMA{order}", "share remaining",
                    path=FIG / "06_impulse_response.png")
print(pd.Series(persistence))

# Cross-check against the teammate's notebook (analysis/VIX_kelvin.ipynb): its
# ARMA(1,1) on Δ log VIX reported ar.L1 = 0.8621, ma.L1 = -0.9547 on the same
# training days. ARIMA(1,1,1) on log VIX is the same model, so it should match.
check = models.fit_arima(y_train, (1, 1, 1))
pd.DataFrame({"this_script": check.params[["ar.L1", "ma.L1"]],
              "teammate_notebook": pd.Series({"ar.L1": 0.8621, "ma.L1": -0.9547})}).to_csv(
    TAB / "06_crosscheck_teammate.csv")

# %% Step 7: five-session forecast, fixed origin, 95% intervals (log scale + VIX scale)
holdouts = {}
for k, (o, f) in fits.items():
    fc = forecast.model_forecast(f, steps=len(y_test))
    hold = forecast.holdout_table(fc, y_test, forecast.naive_forecast(y_train, steps=len(y_test), method=NAIVE))
    for col in ("actual", "forecast", "lower", "upper", "naive"):
        hold[f"VIX_{col}"] = np.exp(hold[col])      # exp(log forecast) = median VIX forecast
    holdouts[k] = hold
    hold.to_csv(TAB / f"07_holdout_forecast_{k}.csv")
pd.concat({k: forecast.accuracy(h) for k, h in holdouts.items()}, axis=1).to_csv(TAB / "07_holdout_accuracy.csv")
plots.forecast_plot(y_train, y_test, holdouts["primary"], f"log VIX: five-session forecast, ARIMA{order}",
                    tail=14, ylabel="ln(VIX)", path=FIG / "07_forecast.png")

# Rolling origins, as for the S&P 500: order frozen at the first origin (chosen
# within the primary family), plus the final order and the alternative.
first_size = forecast.rolling_training_sizes(len(y_train)).start
early = models.compare_models(y_train.iloc[:first_size], CANDIDATES[D_PRIMARY])
try:
    rolling_order = chosen_order(early)
except RuntimeError:   # no adequate model on the early data: fall back to the final order
    rolling_order = order
rolling_runs = {"fixed_at_first_origin": rolling_order}
if rolling_order != order:
    rolling_runs["final_order_retrospective"] = order
if alt_order is not None:
    rolling_runs["alternative"] = alt_order
rolling_errors, rolling_metrics = {}, {}
for run, run_order in rolling_runs.items():
    try:
        errors, summary = forecast.rolling_origin(y_train, run_order, naive_method=NAIVE)
    except RuntimeError as exc:   # e.g. non-convergence at one origin: record, do not crash
        print(f"Rolling run {run} skipped: {exc}")
        continue
    rolling_errors[run] = errors.assign(model=f"ARIMA{run_order}")
    rolling_metrics[run] = summary.assign(model=f"ARIMA{run_order}")
if rolling_errors:
    pd.concat(rolling_errors, names=["evaluation"]).droplevel(1).to_csv(TAB / "07_rolling_errors.csv")
    pd.concat(rolling_metrics, names=["evaluation", "h"]).to_csv(TAB / "07_rolling_origin.csv")

# %% Step 8: sensitivity to the sample start (same windows as the S&P 500)
windows = []
coefficients = {}
history = snapshot
try:
    supplement = data.load_snapshot(config.VIX_ROBUSTNESS_SUPPLEMENT)
except (FileNotFoundError, ValueError):
    pass
else:
    extra = supplement.loc[supplement.index.difference(snapshot.index)]
    history = pd.concat([extra, snapshot], verify_integrity=True).sort_index()
for start in (config.START_DATE, *config.VIX_ROBUSTNESS_WINDOWS):
    if pd.Timestamp(start).year < history.index[0].year:
        windows.append({"requested_start": start, "status": "historical coverage unavailable"})
        continue
    window = transforms.log_level(history.loc[start:y_train.index[-1], "close"], "log_vix")
    comparisons = (table[table["d"] == D_PRIMARY] if start == config.START_DATE
                   else models.compare_models(window, CANDIDATES[D_PRIMARY]))
    fixed = res if start == config.START_DATE else models.fit_arima(window, order)
    coefficients[start] = models.coef_table(fixed)
    windows.append({
        "requested_start": start, "status": "fitted", "values": len(window),
        "first_value": window.index[0].date(), "last_value": window.index[-1].date(),
        "reselected_order": order_or_note(comparisons), "fixed_order": str(order),
        "fixed_order_converged": models.has_converged(fixed),
        "half_life_days": models.half_life(fixed, steps=1000),
        **diagnostics.adequacy_row(models.residuals(fixed), order[0], order[2], config.LJUNG_BOX_LAGS),
    })
pd.DataFrame(windows).to_csv(TAB / "08_robustness_windows.csv", index=False)
pd.concat(coefficients, names=["requested_start", "parameter"]).to_csv(
    TAB / "08_robustness_coefficients.csv")

# %% Influence check (same tools as the S&P 500, applied to the VIX's question)
# For the VIX the question is: do a few extreme days drive the persistence
# estimate or the "adequate" verdict? (T1 is S&P-specific: it dissects the single
# lag-3 feature that motivated MA(3); the VIX model has no such single-lag feature.)

# T2: residual autocorrelation with usual vs variance-robust standard errors
racf = influence.robust_acf(resid)
racf.to_csv(TAB / "10b_robust_acf_residuals.csv")
plots.robust_acf_plot(racf, f"VIX ARIMA{order} residuals: ACF with usual and robust bands",
                      path=FIG / "10b_robust_acf_residuals.png")
pd.concat({
    "Ljung_Box_usual": diagnostics.ljung_box(resid, model_df=order[0] + order[2])["p_value"],
    "portmanteau_robust": influence.robust_portmanteau(resid, model_df=order[0] + order[2])["p_value"],
}, axis=1).to_csv(TAB / "10b_joint_tests_residuals.csv")

# T3: extreme innovations (|robust z| of residuals) -> pulse dummies -> refit
extremes = influence.extreme_dates(resid)
extremes.to_csv(TAB / "10c_extreme_days.csv")
refits = []
for label, exog in [("no dummies", None),
                    (f"{len(extremes)} pulse dummies", influence.pulse_dummies(y_train.index, extremes.index))]:
    if exog is not None and exog.shape[1] == 0:
        continue
    f = models.fit_arima(y_train, order, exog=exog)
    refits.append({
        "specification": label, "converged": models.has_converged(f),
        **{name: f.params[name] for name in f.params.index if name.startswith(("ar.", "ma."))},
        "half_life_days": models.half_life(f, steps=1000),
        "min_LB_p": diagnostics.ljung_box(models.residuals(f), model_df=order[0] + order[2])["p_value"].min(),
    })
pd.DataFrame(refits).set_index("specification").to_csv(TAB / "10c_pulse_dummy_refit.csv")

# T4: rolling-origin Diebold-Mariano tests, primary vs random walk and vs alternative
main_run = "final_order_retrospective" if "final_order_retrospective" in rolling_errors else "fixed_at_first_origin"
dm_parts = {}
if main_run in rolling_errors:
    dm_parts["vs random walk"] = influence.dm_by_horizon(
        rolling_errors[main_run], rolling_errors[main_run], bench_col="naive_error")
    if "alternative" in rolling_errors:
        dm_parts["vs alternative"] = influence.dm_by_horizon(rolling_errors[main_run], rolling_errors["alternative"])
if dm_parts:
    dm = pd.concat(dm_parts, names=["comparison"])
    dm.to_csv(TAB / "10d_diebold_mariano.csv")
    print(dm)

# %% Joint view with the S&P 500 (links SQ3 and SQ4 across the two series)
if sp is not None:
    sp_ret = transforms.log_return(sp["close"]).rename("SP500_log_return_pct")
    joint = vix.rename("VIX_close").to_frame().join([sp_ret, y.diff().rename("diff_log_VIX")])
    hold_primary = holdouts["primary"].set_index("date")
    joint_week = joint.loc[y_test.index].join(hold_primary[["VIX_forecast", "VIX_lower", "VIX_upper"]])
    joint_week.to_csv(TAB / "11_joint_holdout_week.csv")
    train_joint = joint.loc[:y_train.index[-1]].dropna()
    pd.Series({
        "same_day_corr_SP500_return_vs_diff_log_VIX": train_joint["SP500_log_return_pct"].corr(train_joint["diff_log_VIX"]),
        "n": len(train_joint),
    }).to_csv(TAB / "11_training_correlation.csv")
    print(joint_week)

plt.close("all")
