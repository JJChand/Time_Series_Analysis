# GARCH(1,1) and HAR extensions (S&P 500 & VIX) / GARCH(1,1) 与 HAR 延伸分析（S&P 500 與 VIX）

**3 January 2023 to 27 November 2026 · 980 trading sessions / 2023 年 1 月 3 日至 2026 年 11 月 27 日 · 980 個交易日**

Both series pass the mean-residual Ljung–Box checks in the primary Box–Jenkins pipeline (`analysis/sp500.py` and `analysis/vix.py`) yet reject constant variance under McLeod–Li. This extension models conditional heteroskedasticity directly via Student-$t$ GARCH(1,1) on S&P 500 daily log returns and joint ARMA–GARCH(1,1) (plus HAR-VIX as a point-forecast benchmark) on $\ln(\mathrm{VIX})$, using the exact same frozen snapshots and train/hold-out split (`2026-11-19` cutoff; hold-out `2026-11-20` to `2026-11-27`).

在主體 Box–Jenkins 流程（`analysis/sp500.py` 與 `analysis/vix.py`）中，S&P 500 與 VIX 的均值殘差均通過 Ljung–Box 檢定，但平方殘差的 McLeod–Li 檢定均強烈拒絕常數變異數。本延伸分析沿用完全相同的凍結快照與訓練／留出切分（訓練截至 `2026-11-19`，留出 `2026-11-20` 至 `2026-11-27`），分別針對 S&P 500 日對數收益率建立 Student-$t$ GARCH(1,1) 模型，以及針對 $\ln(\mathrm{VIX})$ 建立聯合估計的 ARMA–GARCH(1,1) 模型（並以 HAR-VIX 作為點預測基準）。

---

## 1. S&P 500 GARCH(1,1) (`analysis/sp500_garch.py`)

| Model on S&P 500 returns ($n = 974$) / 模型 | $k$ | Log-lik | AIC | BIC | Std. $z^2$ LB $p$ ($K = 5, 10, 20$) |
|---|---:|---:|---:|---:|---|
| **Constant-mean Student-$t$ GARCH(1,1)** | 5 | −1197.75 | **2405.51** | **2429.91** | 0.00043, 0.00491, 0.1066 |
| Constant-mean Normal GARCH(1,1) | 4 | −1226.86 | 2461.72 | 2481.25 | 0.00048, 0.00492, 0.1103 |
| Constant-mean homoskedastic Student-$t$ | 3 | −1227.15 | 2460.30 | 2474.94 | $3.7\times 10^{-43}$, $1.1\times 10^{-42}$, $2.1\times 10^{-37}$ |
| Joint MA(3)–GARCH(1,1) Student-$t$ | 8 | −1196.36 | 2408.73 | 2447.78 | 0.00189, 0.01603, 0.2069 |

* **Fitted primary equation / 入選主方程:**
  $r_t = 0.10268 + \varepsilon_t$, $h_t = 0.05574 + 0.09773\,\varepsilon_{t-1}^2 + 0.83271\,h_{t-1}$, with $\hat\nu = 5.96$ (robust SEs: 0.0240, 0.0215, 0.0265, 0.0385, 1.1247). Persistence $\hat\alpha + \hat\beta = 0.9304$ (half-life $\approx 9.61$ sessions; unconditional SD $0.8952\%$). An independent Nelder–Mead verification matches parameters to within $2.89\times 10^{-7}$.
* **Joint MA(3)–GARCH(1,1):** AIC rises from 2405.51 to 2408.73; the third MA coefficient shrinks to $-0.0417$ (robust $p = 0.242$), reinforcing that the lag-3 return signal is not robust once time-varying variance is modelled.
* **Out-of-sample evaluation / 樣本外評估:** Over the 5-day hold-out, return RMSE is 2.7600% vs 2.7706% for zero returns, and mean QLIKE is 5.1011 vs 8.6078 for the constant-variance baseline. Across 60 training-period rolling origins, GARCH achieves lower mean QLIKE at horizons $h = 1\dots 4$ (e.g., 0.7411 vs 0.8592 at $h=1$, gain 0.1180, HAC 95% CI $[-0.0015, 0.2376]$), though 95% HAC intervals include zero at all five horizons.

[S&P 500 GARCH models](tables/sp500/12_garch_models.csv) · [Coefficients](tables/sp500/12_garch_coefficients.csv) · [Holdout](tables/sp500/12_garch_holdout.csv) · [Rolling 60](tables/sp500/12_garch_rolling_60.csv) · [QLIKE CIs](tables/sp500/12_garch_rolling_qlike_ci.csv)

![S&P 500 daily return magnitude vs Student-t GARCH(1,1) conditional volatility](figures/sp500/12_garch_volatility.png)

---

## 2. VIX GARCH(1,1) & HAR (`analysis/vix_garch.py`)

### 2.1 Joint Student-$t$ ARMA–GARCH(1,1) (`burn = 25`, $n_{\text{eff}} = 950$)

| Model on scaled $100(\ln\mathrm{VIX}_t - 3)$ / 模型 | $k$ | AIC | BIC | $\hat\alpha + \hat\beta$ | Std. $z^2$ LB $p$ ($K=5,10,20$) |
|---|---:|---:|---:|---:|---|
| AR(1) iid-$t$ | 4 | 6359.14 | 6378.57 | — | $2.8\times 10^{-14}$, $3.3\times 10^{-12}$, $3.6\times 10^{-9}$ |
| AR(1)–GARCH(1,1) Student-$t$ | 6 | 6290.87 | **6320.01** | 0.8757 | 0.8225, 0.9573, 0.9983 |
| ARMA(2,2) iid-$t$ | 7 | 6349.97 | 6383.97 | — | $2.9\times 10^{-12}$, $2.3\times 10^{-10}$, $1.3\times 10^{-7}$ |
| **ARMA(2,2)–GARCH(1,1) Student-$t$** | 9 | **6282.95** | 6326.66 | 0.8903 | 0.8312, 0.9543, 0.9982 |

* **Fitted joint equation (log units) / 聯合估計主方程（對數尺度）:**
  $\hat\mu = 2.64583$, $\hat\phi_1 = 1.75193$, $\hat\phi_2 = -0.75830$, $\hat\theta_1 = -0.89203$, $\hat\theta_2 = 0.01551$, $h_t = 0.0008015 + 0.17951\,\varepsilon_{t-1}^2 + 0.71076\,h_{t-1}$, $\hat\nu = 3.56$. Persistence is 0.8903 (half-life $\approx 6$ sessions). Standardized squared residuals pass Ljung–Box ($p = 0.831, 0.954, 0.998$) and ARCH-LM(10) ($p = 0.955$). Results are stable across `burn = 15, 25, 40`.
* **Two-stage Engle–Ng sign/size bias check:** Joint F-test $p = 0.277$ on ARMA(2,0,2) residuals and $p = 0.226$ on AR(1) residuals, showing no strong asymmetric leverage bias left in standardized innovations.

### 2.2 HAR point-forecast comparison & 60-origin interval evaluation

* **HAR(1,5,22) point forecasts:** Across the 60 original rolling origins, HAR achieves slightly lower log-scale RMSE than AR(1) and Random Walk across all horizons (`0.0987` vs `0.0999` vs `0.1030` at $h=1$; `0.1447` vs `0.1479` vs `0.1557` at $h=5$), with similar behavior in the 246-origin 2025 sensitivity window.
* **5-day hold-out (VIX):** `ARMA(2,2)–GARCH(1,1)` has log-scale RMSE `0.15845` (vs `0.13892` for fixed-variance Gaussian `ARMA(2,2)` and `0.13847` for RW), covering 4 of 5 observations (day-1 jump to 35.89 exceeds the 34.20 upper bound) while achieving a lower interval score (`1.0722` vs `1.4673`).
* **60-origin rolling interval evaluation:** `ARMA(2,2)–GARCH(1,1)` improves average 95% interval score over `ARMA(2,2) iid t` at every horizon (`0.6138` vs `0.6513` at $h=1$; `0.9251` vs `1.0290` at $h=5$) and achieves positive mean 1-step same-target QLIKE improvement (`0.3183`, HAC 95% CI $[-0.2934, 0.9300]$), while point RMSE remains essentially unchanged (`0.09858` vs `0.09836` at $h=1$; `0.15801` vs `0.15808` at $h=5$).

[Joint GARCH models](tables/vix/12_garch_joint_models.csv) · [Joint coefficients](tables/vix/12_garch_joint_coefficients.csv) · [Burn sensitivity](tables/vix/12_garch_burn_sensitivity.csv) · [Two-stage diagnostics](tables/vix/12_garch_twostage_diagnostics.csv) · [Engle-Ng bias](tables/vix/12_engle_ng_bias.csv) · [HAR coefficients](tables/vix/12_har_coefficients.csv) · [HAR rolling](tables/vix/12_har_rolling_comparison.csv) · [Holdout accuracy](tables/vix/12_garch_holdout_accuracy.csv) · [Holdout paths](tables/vix/12_garch_holdout_forecast.csv) · [Rolling 60](tables/vix/12_garch_rolling_60.csv) · [Rolling CIs](tables/vix/12_garch_rolling_ci.csv)

![log VIX conditional volatility](figures/vix/12_garch_volatility.png)

![VIX 5-day ARMA(2,2)-GARCH(1,1) hold-out forecast](figures/vix/12_garch_forecast.png)

---

## Reproduce / 複現

Run from the repository root using the committed snapshots in `data/snapshot/` (no external raw data required):

```text
python -m pip install -r requirements.txt
python analysis/sp500_garch.py
python analysis/vix_garch.py
python -m pytest -q
```
