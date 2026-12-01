# %% [markdown]
# # S&P 500: Box-Jenkins analysis of daily log returns
# Owner: Li Haohua · Series: `sp500` · Sub-questions: SQ1-SQ4 (README section 2)
#
# Run cell by cell in VS Code / Jupyter (`# %%` cells), or as a script:
#     python analysis/sp500.py
# Lines marked TODO need a human decision after looking at the output.

# %% Setup
import sys
from pathlib import Path

if "__file__" in globals():
    ROOT = Path(__file__).resolve().parents[1]
else:  # interactive window: cwd may be the repo root or analysis/
    ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from tsa import config, data, diagnostics, forecast, models, plots, stationarity, transforms

SERIES = "sp500"
FIG = config.FIG_DIR / SERIES
TAB = config.TABLE_DIR / SERIES
TAB.mkdir(parents=True, exist_ok=True)
NAIVE = "zero"   # random walk in price = tomorrow's return is 0

# %% Load data (frozen snapshot; see README section 9)
df = data.load_aligned()[SERIES]
close = df["close"].rename("S&P 500 close")
print(f"{len(df)} trading days: {df.index.min().date()} -> {df.index.max().date()}")

# %% [markdown]
# ## Step 1: Background
# See README section 0 (glossary and FAQ). Summarize it in the report.

# %% Step 2: time plot, Box-Cox, stationarity of the (log) price
plots.time_plot(close, "S&P 500 daily close", "index level", path=FIG / "01_price.png")
lam = stationarity.boxcox_lambda(close)
print(f"Box-Cox lambda for the price: {lam:.3f}  (near 0 -> log)")

log_price = transforms.log_level(close, "log_price")
st_price = stationarity.stationarity_table({"log price": log_price})
st_price.to_csv(TAB / "02_stationarity_log_price.csv")
print(st_price)

# %% Step 3: transform to a stationary series = log returns
y = transforms.log_return(close)            # 100 * diff(log price)
plots.time_plot(y, "S&P 500 daily log return (%)", "%", path=FIG / "03_log_return.png")
st_ret = stationarity.stationarity_table({"log return": y})
st_ret.to_csv(TAB / "03_stationarity_log_return.csv")
print(st_ret)
# TODO(report): state the reasons. Expected: log price non-stationary,
# log return stationary -> d = 1 on log price = ARMA on returns.

# %% Hold out the last 5 values (guideline)
y_train, y_test = data.split_holdout(y)
print(f"train n = {len(y_train)}, hold-out = {list(y_test.index.date)}")

# %% Step 4: identify candidate models from ACF / PACF
plots.acf_pacf(y_train, "S&P 500 log return", path=FIG / "04_acf_pacf.png")

# TODO: update after reading the ACF (cut-off -> MA order) and PACF (cut-off -> AR order).
# Orders are for the RETURN series, so d = 0.
CANDIDATES = [(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1), (2, 0, 0)]

# %% Step 5a-b: estimate by MLE; Ljung-Box (K = 5, 10, 20) and McLeod-Li
table = models.compare_models(y_train, CANDIDATES)
table.to_csv(TAB / "05_candidate_models.csv")
pd.set_option("display.width", 200)
print(table.round(4))
# Columns LB_p_K*: Ljung-Box p-values (mean adequate if all > 0.05)
# Columns ML_p_K*: McLeod-Li p-values (SQ3: small -> volatility clustering remains)

# %% Step 6: select by AIC among adequate models
chosen_name = models.select_by_aic(table)
print("AIC choice among Ljung-Box-adequate models:", chosen_name)
# TODO: confirm or override with a reason (e.g. prefer the simpler model if AIC is close).
CHOSEN = (0, 0, 0) if chosen_name is None else tuple(int(table.loc[chosen_name, k]) for k in "pdq")

res = models.fit_arima(y_train, CHOSEN)
print(res.summary())
models.coef_table(res).to_csv(TAB / "06_chosen_coefficients.csv")

# %% Step 5c: overfitting check on the chosen model
over = models.overfit_check(y_train, CHOSEN)
over.to_csv(TAB / "05c_overfit_check.csv")
print(over.round(4))

# %% SQ3: is the chosen model adequate in the VARIANCE too?
resid = models.residuals(res)
print("Ljung-Box on residuals:\n", diagnostics.ljung_box(resid, model_df=CHOSEN[0] + CHOSEN[2]).round(4))
print("McLeod-Li (squared residuals):\n", diagnostics.mcleod_li(resid).round(4))
plots.acf_pacf((resid - resid.mean()) ** 2, "squared residuals", path=FIG / "05_sq_resid_acf_pacf.png")

# %% Step 5d-e: alternatives if inadequate
# TODO: if Ljung-Box fails, try higher orders here and re-run compare_models.
# If only McLeod-Li fails: the mean model is fine; name GARCH as the suggested
# alternative for the variance (optional bonus, README 5.4).
ALTERNATIVES = []
if ALTERNATIVES:
    print(models.compare_models(y_train, ALTERNATIVES).round(4))

# %% Step 7: forecast the 5 held-out values; compare with truth and the naive forecast
fc = forecast.model_forecast(res)
naive = forecast.naive_forecast(y_train, method=NAIVE)
hold = forecast.holdout_table(fc, y_test, naive)
hold.to_csv(TAB / "07_holdout_forecast.csv", index=False)
print(hold.round(4))
print(forecast.accuracy(hold).round(4))
plots.forecast_plot(y_train, y_test, hold, "S&P 500 log return: 5-day forecast", ylabel="%",
                    path=FIG / "07_forecast.png")

# %% Step 7+: rolling-origin evaluation (README 5.3; training data only)
_, roll = forecast.rolling_origin(y_train, CHOSEN, naive_method=NAIVE)
roll.to_csv(TAB / "07_rolling_origin.csv")
print(roll.round(4))

# %% Optional (SQ5 bonus): Parkinson realized volatility from High/Low
rv = transforms.parkinson_vol_annualized(df["high"], df["low"])
plots.time_plot(rv, "S&P 500 Parkinson volatility (annualized %)", "%", path=FIG / "09_parkinson_vol.png")
rv.to_frame().to_csv(TAB / "09_parkinson_vol.csv")

# %% [markdown]
# ## Step 8: insights
# TODO(report): answer SQ1-SQ4 for the S&P 500 in plain words, then compare with the VIX results.
