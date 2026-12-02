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

from tsa import config, data, diagnostics, forecast, models, plots, stationarity, transforms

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
plt.close("all")
