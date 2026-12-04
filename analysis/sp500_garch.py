# %% [markdown]
# # S&P 500 daily log returns: GARCH(1,1) extension
# Run from the repository root with `python analysis/sp500_garch.py`.
# Reads the frozen repository snapshot via `tsa.data.load_snapshot`.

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
from scipy.stats import t as student_t

from tsa import config, data, garch, transforms

SERIES = "sp500"
FIG = config.FIG_DIR / SERIES
TAB = config.TABLE_DIR / SERIES
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# %% Step 1: load frozen snapshot and apply the project hold-out split
snapshot = data.load_snapshot(SERIES)
df = snapshot.loc[config.START_DATE:config.END_DATE]
if (
    len(df) != config.SP500_EXPECTED_SESSIONS
    or df.index[0] != pd.Timestamp(config.START_DATE)
    or df.index[-1] != pd.Timestamp(config.END_DATE)
    or (df.index.dayofweek >= 5).any()
):
    raise ValueError("S&P 500 snapshot does not match expected study window.")

returns = transforms.log_return(df["close"])
y_train, y_test = data.split_holdout(returns)
if not y_test.index.equals(pd.DatetimeIndex(config.SP500_HOLDOUT_DATES)):
    raise ValueError(f"Unexpected hold-out dates: {list(y_test.index.date)}")

r = y_train.to_numpy()
r_test = y_test.to_numpy()
dates_test = y_test.index
print(f"Training returns: n={len(r)} (through {y_train.index[-1].date()}), hold-out n={len(r_test)}")

# %% Step 2: Fit GARCH(1,1) specifications and homoskedastic benchmark
specs = [
    ("SP500 constant-mean GARCH(1,1) Student-t", {"dist": "t", "q": 0, "dynamic": True}, 0),
    ("SP500 constant-mean GARCH(1,1) Normal", {"dist": "normal", "q": 0, "dynamic": True}, 0),
    ("SP500 constant-mean homoskedastic Student-t", {"dist": "t", "q": 0, "dynamic": False}, 0),
    ("SP500 MA(3)-GARCH(1,1) Student-t (joint)", {"dist": "t", "q": 3, "dynamic": True}, 3),
]

fits = {}
model_rows = []
coef_frames = {}
for label, kwargs, mean_df in specs:
    fit = garch.fit_vol(r, **kwargs)
    fits[label] = fit
    row, coef_df = garch.summarize_vol(label, r, fit, mean_df=mean_df)
    model_rows.append(row)
    coef_frames[label] = coef_df

models_df = pd.DataFrame(model_rows).set_index("model")
models_df.to_csv(TAB / "12_garch_models.csv")
pd.concat(coef_frames, names=["model", "parameter"]).to_csv(TAB / "12_garch_coefficients.csv")
print(models_df[["n", "k", "loglik", "AIC", "BIC", "LB_std_sq_K5", "LB_std_sq_K10", "LB_std_sq_K20", "ARCH_LM10_p"]].to_string())

# Independent Nelder-Mead cross-check on the primary Student-t GARCH(1,1)
main_label = specs[0][0]
main_fit = fits[main_label]
check = garch.verify_sp500_garch_mle(r, main_fit)
p_main = main_fit[0]
rho = float(p_main[2] + p_main[3])
half_life = float(np.log(0.5) / np.log(rho))
uncond_sd = float(np.sqrt(p_main[1] / (1.0 - rho)))
print(
    f"Persistence alpha+beta={rho:.6f}, half-life={half_life:.2f} sessions, "
    f"unconditional SD={uncond_sd:.4f}%, Nelder-Mead max param diff={check['max_abs_param_diff']:.2e}"
)

# %% Step 3: Five-session hold-out volatility & return comparison
pred_var = garch.forecast_garch_variance(main_fit, q=0, steps=len(r_test))
baseline_var = float(np.mean(r ** 2))
holdout_df = pd.DataFrame(
    {
        "actual_return_pct": r_test,
        "garch_mean_pct": np.full(len(r_test), p_main[0]),
        "garch_forecast_sd_pct": np.sqrt(pred_var),
        "garch_forecast_var": pred_var,
        "rolling_baseline_sd_pct": np.full(len(r_test), float(np.std(r))),
        "actual_sq_return": r_test ** 2,
        "garch_qlike": garch.qlike(pred_var + p_main[0] ** 2, r_test ** 2),
        "constant_qlike": garch.qlike(baseline_var, r_test ** 2),
    },
    index=dates_test,
)
holdout_df.index.name = "date"
holdout_df.to_csv(TAB / "12_garch_holdout.csv")

one_step_ci = p_main[0] + np.array([-1.0, 1.0]) * np.sqrt(pred_var[0] * (p_main[-1] - 2.0) / p_main[-1]) * student_t.ppf(0.975, p_main[-1])
print(
    f"Holdout QLIKE mean: GARCH={holdout_df['garch_qlike'].mean():.4f} vs "
    f"constant={holdout_df['constant_qlike'].mean():.4f}; "
    f"Return RMSE: GARCH={np.sqrt(np.mean((r_test - p_main[0]) ** 2)):.4f} vs zero={np.sqrt(np.mean(r_test ** 2)):.4f}; "
    f"Day-1 95% interval={one_step_ci}"
)

# %% Step 4: 60-origin rolling evaluation inside the training sample
g_loss, c_loss, g_abs, c_abs, g_ret, z_ret = [], [], [], [], [], []
for end in range(len(r) - config.ROLLING_ORIGINS - config.MAX_HORIZON + 1, len(r) - config.MAX_HORIZON + 1):
    y_sub, future = r[:end], r[end : end + config.MAX_HORIZON]
    f_sub = garch.fit_vol(y_sub)
    p_sub = garch.forecast_garch_variance(f_sub)
    pf = p_sub + f_sub[0][0] ** 2
    pb = float(np.mean(y_sub ** 2))
    g_loss.append(garch.qlike(pf, future ** 2))
    c_loss.append(garch.qlike(pb, future ** 2))
    g_abs.append(np.abs(pf - future ** 2))
    c_abs.append(np.abs(pb - future ** 2))
    g_ret.append((future - f_sub[0][0]) ** 2)
    z_ret.append(future ** 2)

g_loss_arr = np.asarray(g_loss)
c_loss_arr = np.asarray(c_loss)
assert len(g_loss_arr) == config.ROLLING_ORIGINS

rolling_df = pd.DataFrame(
    {
        "garch_qlike": np.mean(g_loss_arr, axis=0),
        "constant_qlike": np.mean(c_loss_arr, axis=0),
        "garch_var_mae": np.mean(g_abs, axis=0),
        "constant_var_mae": np.mean(c_abs, axis=0),
        "garch_mean_rmse": np.sqrt(np.mean(g_ret, axis=0)),
        "zero_mean_rmse": np.sqrt(np.mean(z_ret, axis=0)),
    },
    index=pd.Index(range(1, config.MAX_HORIZON + 1), name="horizon"),
)
rolling_df.to_csv(TAB / "12_garch_rolling_60.csv")

ci_rows = []
for h_idx in range(config.MAX_HORIZON):
    gain, ci_lo, ci_hi = garch.hac_mean_ci(c_loss_arr[:, h_idx] - g_loss_arr[:, h_idx], maxlags=max(3, h_idx))
    ci_rows.append(
        {
            "horizon": h_idx + 1,
            "qlike_gain_vs_constant": gain,
            "hac_95_ci_lower": ci_lo,
            "hac_95_ci_upper": ci_hi,
        }
    )
ci_df = pd.DataFrame(ci_rows).set_index("horizon")
ci_df.to_csv(TAB / "12_garch_rolling_qlike_ci.csv")
print(rolling_df.to_string())
print(ci_df.to_string())

# %% Step 5: Conditional volatility figure
cond_sd = pd.Series(np.sqrt(main_fit[3]), index=y_train.index, name="GARCH(1,1) conditional SD")
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(y_train.index, np.abs(r), color="0.72", lw=0.65, label="|daily log return| (%)")
ax.plot(cond_sd.index, cond_sd.to_numpy(), color="tab:red", lw=1.1, label="Student-t GARCH(1,1) conditional SD (%)")
ax.set(title="S&P 500: daily return magnitude vs. Student-t GARCH(1,1) conditional volatility", ylabel="%")
ax.legend(fontsize=8, loc="upper left")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "12_garch_volatility.png", dpi=150)
plt.close("all")
