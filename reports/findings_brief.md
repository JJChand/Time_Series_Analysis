# Findings brief: technical content for the report writers

**What this is:** the technical substance of the project in one place: what we found, the numbers, why each method was chosen, and what we may and may not claim. Structure, wording and format are left to the writers.
**Source of every number:** the frozen runs of `analysis/sp500.py` and `analysis/vix.py` (Python 3.13, statsmodels 0.15.0), as committed in `reports/tables/` and `reports/figures/`. Each point names its table in brackets, e.g. [sp500/07_holdout_accuracy]. If a number here and a table disagree, the table wins.
**Status:** S&P 500 results final. VIX results final, except one pending modelling decision (§9.1).

---

## 1. The answer in one paragraph

Over 3 Jan 2023 – 27 Nov 2026 (980 trading days), the **direction** of the S&P 500 is unpredictable with Box–Jenkins models. The only structure found, a lag-3 autocorrelation behind an MA(3), comes almost entirely from one pair of days in the April 2025 tariff shock, and it fails all four robustness tests. The **size** of market moves is partly predictable. Log VIX is strongly persistent and mean-reverting, and a simple AR(1) beats the random walk at every forecast horizon in 60 rolling forecasts (RMSE 3–5% lower; significant one day ahead only). Both series show volatility clustering in their residuals. The two are tightly linked: same-day correlation between S&P 500 returns and VIX changes is **−0.82**. All conclusions are for this **case study** (these two series, this window), not general laws.

---

## 2. Data facts

| Item | Value | Source |
|---|---|---|
| Window | 3 Jan 2023 – 27 Nov 2026, 980 NYSE sessions (incl. 27 Nov 2026 half-day; excludes 9 Jan 2025 special closure and 26 Nov 2026 Thanksgiving) | `reports/sp500.md` §1 |
| S&P 500 | Yahoo Finance `^GSPC`, unadjusted index OHLC, via desktop PostgreSQL `mystock.market.daily_bars` | [data/snapshot/manifest.json] |
| VIX | Cboe daily close, same database | [data/snapshot/manifest.json] |
| Same days? | Yes: the VIX script checks the 980 dates equal the S&P 500's exactly | `analysis/vix.py` step 1 |
| Data quality | No missing values, duplicates, non-positive prices or OHLC range errors; dates match the NYSE calendar | `reports/sp500.md` §1 |
| Spot checks | 17 Nov close 7,340.53 and 18 Nov close 7,323.63 match news reports (Zacks; Dow Jones Newswires) | — |
| Training / hold-out | Training to 19 Nov 2026; hold-out = 20, 23, 24, 25, 27 Nov 2026 (the guideline's "last 5 values") | both scripts check these exact dates |
| Training sizes | S&P 500: 975 prices → 974 returns. VIX: 975 log levels | [sp500/01_return_summary], [vix/01_level_summary] |
| 2021–22 supplement | 503 extra S&P 500 days from Yahoo, used **only** for a robustness window; matched the database exactly on all 250 overlapping 2023 days | [data/snapshot/manifest.json] |

**Descriptive numbers**
- S&P 500: 3,824.14 (3 Jan 2023) → 7,175.83 (19 Nov 2026), **+87.6%**. Mean daily log return 0.065% (≈16% a year), daily sd 0.94% (≈14.9% a year). Largest moves: **+9.09%** (9 Apr 2025, tariff pause), **−6.16%** (4 Apr 2025). [sp500/01_return_summary]
- VIX: mean 17.5, median 16.7, min 11.86 (2024), max **52.33** (2025, tariff shock). Yearly means: 16.9 (2023), 15.6 (2024), 19.0 (2025), 18.6 (2026). [vix/01_level_summary], [vix/01_sample_coverage]
- Hold-out week: 19 Nov VIX close 28.44 → **35.89** on 20 Nov (S&P 500 −3.77%) → 26.62 on 23 Nov (S&P 500 +4.62%). [vix/11_joint_holdout_week]

---

## 3. Method choices and why (the "engineering justification")

| Choice | Reason to give |
|---|---|
| S&P 500 for "return", VIX for "risk" | The S&P 500 is a holdable basket (index funds), so its % change *is* an investor's return. VIX² ≈ the options market's expected variance of the S&P 500 over the next 30 days. Return = mean of returns, risk = variance (Markowitz 1952; Cryer & Chan 2008, ch. 12). Caveats: price index excludes dividends (~0.005%/day, negligible); VIX includes a fear premium. |
| Only these two series, not DJI/NASDAQ | Those move almost in lockstep with the S&P 500 and would repeat its result. |
| Window 2023–2026 | Long enough for precision (ACF band ±0.063 at n ≈ 975) and to contain two big VIX spike-and-decay episodes (Aug 2024, Apr 2025); excludes the 2020 COVID regime. |
| Log returns for the S&P 500 | `r = 100·ln(P_t/P_{t−1})` = first difference of log price = the course's "log then difference". Additive over time. |
| Log level for the VIX | Variance grows with the level; log is the conventional, interpretable choice. Box–Cox λ = −1.44 points to an even stronger transform; we keep log for interpretability (say so). |
| ADF **and** KPSS | Opposite null hypotheses; together they detect the borderline case (VIX). |
| Rule for VIX differencing, fixed in advance | ADF rejects a unit root → main family d = 0; the d = 1 family is always fitted as the alternative. AIC compared only within the same d. |
| Ljung-Box at K = 5, 10, 20 | Guideline "several K"; large K exposes long memory. Degrees of freedom adjusted by p + q. |
| McLeod–Li on squared residuals | Ljung-Box checks the mean only; McLeod–Li checks whether the *size* of residuals is predictable (volatility clustering). |
| Benchmarks | S&P 500: zero return (random walk in price). VIX: tomorrow = today (random walk in log VIX). Also constant mean for the S&P 500. |
| 60 rolling origins, horizons 1–5 | The 5-day hold-out is one path only; rolling inside the training period gives 60 comparisons without touching the hold-out. Order fixed at the first origin to avoid look-ahead. |
| Influence check (T1–T4) | Usual ACF bands and Ljung-Box assume constant variance, which McLeod–Li rejects; a single extreme episode can then fake a "significant" autocorrelation. Tests and pass rules were fixed before seeing results. |
| Not machine learning | Classical statistical modelling: few interpretable parameters, chosen by ACF/PACF, tests and AIC (README §5.6). |

---

## 4. S&P 500 results (by guideline step)

**SQ1 / steps 2–3: stationarity**
- Price and log price non-stationary: ADF p = 0.68 and 0.57; KPSS p ≤ 0.01. Log return stationary: ADF −17.15 (p ≈ 7×10⁻³⁰), KPSS p ≥ 0.10. [sp500/02_stationarity_log_price], [sp500/03_stationarity_log_return]
- Box–Cox λ on price = 0.515. Logs chosen for meaning (proportional moves), not because of λ. Box–Cox on a trending price is not very informative. [sp500/02_boxcox]

**SQ2 / steps 4–6: model identification and selection**
- ACF/PACF: weak isolated spikes at lags 3 (≈ −0.076) and 20; no cut-off pattern. [sp500/04_acf_pacf], figure `sp500/04_acf_pacf.png`
- Candidate grid: constant mean, AR(1–4), MA(1–4), ARMA(1,1), ARMA(2,2). Lowest AIC among converged, Ljung-Box-adequate fits: **MA(3)**, AIC 2635.54. Constant mean: AIC 2637.32, but **lowest BIC** (2647.08 vs 2659.95). ΔAIC = 1.78 < 2. [sp500/05_candidate_models]
- MA(3) estimates: const 0.0648 (p = 0.03), ma.L1 −0.044 (p = 0.017), ma.L2 0.014 (p = 0.59), **ma.L3 −0.081 (p = 7.5×10⁻⁵)**. [sp500/06_chosen_coefficients]
- Overfitting: adding ar.L1 → p = 0.127, ΔAIC +0.49 (supports MA(3)); adding ma.L4 → p = 0.042 but ΔAIC +0.12 (mixed). [sp500/05c_overfit_check]
- Residuals: Ljung-Box p = 0.40 / 0.55 / 0.24 (pass). McLeod–Li p ≈ 10⁻⁴⁹ to 10⁻⁴³ (strong rejection). [sp500/06_residual_diagnostics]
- Robustness windows: reselected order = ARMA(1,1) from 2021, MA(3) from 2023, MA(4) from 2024. **Order unstable**; refitted ma.L3 stays negative. [sp500/08_robustness_windows]

**Influence check on the lag-3 feature: fails all four tests** [sp500/10_verdict]
| Test | Result |
|---|---|
| T1 influence | The pair 4 Apr → 9 Apr 2025 (−6.2%, +9.0% demeaned) contributes −0.066 of ρ₃ = −0.076 (**87%**). Without April 2025, ρ₃ = **−0.010**; without any other month it stays ≈ −0.07 to −0.09. [sp500/10a_*], figure `10a_leave_one_month_out.png` |
| T2 robust significance | Variance-robust p at lag 3 = **0.30** (robust band ±0.145 vs usual ±0.063). Robust joint test p = 0.85 / 0.92 / 0.54. Even the usual Ljung-Box on raw returns does not reject (p = 0.11 / 0.20 / 0.09). [sp500/10b_*], figure `10b_robust_acf.png` |
| T3 extreme days | 5 days with robust |z| > 5 (9, 4, 3, 10 Apr 2025; 5 Nov 2026). With pulse dummies, ma.L3 −0.081 → **−0.040 (p = 0.14)**, and the constant mean wins on AIC by 4.48. [sp500/10c_*] |
| T4 out of sample | MA(3) vs constant mean at h = 1: DM = −0.05, **p = 0.96**. (h = 5 shows p = 0.002, but the loss difference is 0.00007: the two forecasts are nearly identical, so not meaningful.) [sp500/10d_diebold_mariano] |
- One honest footnote: lag 20 stays significant with robust errors (robust p ≈ 0.004). Among 40 lags tested, about two false alarms are expected at 5%, and nothing in the method predicts a 20-day effect; treat as noise. [sp500/10b_robust_acf]

**SQ4 / step 7: forecasts**
- Hold-out (MA(3)): forecasts 0.26, 0.06, 0.25, 0.06, 0.06%; actuals −3.77, +4.62, −0.50, −0.25, +1.58%. RMSE **2.83** vs zero-return **2.77**; MAE 2.23 vs 2.15. **3 of 5** inside the 95% interval: the two misses are the crash/rebound days. [sp500/07_holdout_*], figure `07_forecast.png`
- Rolling (60 origins): MA(4) (fixed at first origin) and MA(3) (retrospective) **never** beat zero return in RMSE at any horizon; e.g. h = 1: 0.937 / 0.934 vs 0.930. Constant mean also slightly worse than zero (0.934). Interval coverage 92–95%. [sp500/07_rolling_origin], [sp500/10d_rolling_constant_mean]

**SQ3 for the S&P 500:** mean adequate, variance not. McLeod–Li stays significant even after removing April 2025 (p ≈ 10⁻⁴ to 10⁻⁷), so volatility clustering is not an artifact of one episode; only its extreme p-values are.

**Extension: Parkinson realized volatility** (from daily high/low, annualized): mean 9.8%, median 8.3%, max **97.5%** (9 Apr 2025). Under-states total volatility because it ignores overnight gaps (compare close-to-close 14.9%). [sp500/09_parkinson_summary]

**Conclusion to state:** MA(3) is the formal AIC choice (guideline step 6), but its lag-3 feature is one tariff-shock episode, not a stable property. For forecasting the mean, S&P 500 daily returns behave like **white noise with a small positive drift**.

---

## 5. VIX results (by guideline step)

**SQ1 / steps 2–3: stationarity (the predicted borderline case)**
- log VIX: ADF −5.41 (p = 3.2×10⁻⁶) **rejects** a unit root; KPSS 0.58 (p = 0.024) **rejects** stationarity. Δ log VIX: both tests say stationary. Raw VIX behaves the same as log VIX. [vix/02_stationarity]
- Reading: ADF's strong rejection says no unit root; a KPSS rejection with ADF also rejecting is a typical sign of **long memory or level shifts**. Rule → primary family d = 0, alternative d = 1.

**SQ2 / steps 4–6: structure**
- Level ACF: 0.923 (lag 1), 0.862 (2), 0.806 (3), 0.715 (5), 0.43 (20). PACF: 0.923 at lag 1, then ≈ 0 (0.066 at lag 2). [vix/04_acf_pacf]
  - Textbook reading: PACF cuts off after lag 1 → **AR(1)**.
  - But the ACF decays **slower** than AR(1) allows: 0.923²⁰ ≈ 0.20 vs observed 0.43. This is the long-memory / "two-speed" signature, and why richer ARMA fits do slightly better.
- Candidates (d = 0): ARMA(2,2) AIC −2214.84; ARMA(1,1) −2214.73; AR(2) −2214.57; AR(1) −2213.05 but **lowest BIC** (−2198.40). All adequate in Ljung-Box. [vix/05_candidate_models]
- Candidates (d = 1): best ARIMA(1,1,2), AIC −2210.92. ARIMA(0,1,0) (random walk), (0,1,1), (1,1,0) fail Ljung-Box. [vix/05_candidate_models]
- Selected primary (current run): **ARIMA(2,0,2)**. ar.L1 1.78, ar.L2 −0.79, ma.L1 −0.91, ma.L2 0.02 (**p = 0.41**). Long-run level exp(2.854) = **17.4** VIX points. [vix/06_chosen_coefficients], [vix/06_persistence] ⚠ see §9.1.
- Persistence: impulse response halves after **8 trading days**; sum of AR coefficients 0.995. The AR polynomial's roots are ≈ 0.971 (slow, half-life ≈ 24 days) and 0.810 (fast, ≈ 3 days). The fast root is largely offset by an MA root at 0.885. In plain words: **shocks fade quickly at first, then a slow component lingers**. For comparison, a pure AR(1) at φ ≈ 0.923 implies a half-life of ≈ 9 days. [vix/06_persistence], figure `vix/06_impulse_response.png`
- Residuals: Ljung-Box p = 0.71 / 0.53 / 0.81; robust version agrees (0.81 / 0.55 / 0.87). McLeod–Li p ≈ 10⁻¹³ to 10⁻⁸: **the VIX's own changes cluster** (calm and turbulent stretches). [vix/06_residual_diagnostics], [vix/10b_joint_tests_residuals]
- Robustness: 2024-start window reselects ARIMA(2,0,1); fixed ARIMA(2,0,2) refit did not converge at the default limit (converged with more iterations); half-life 7–8 days in both windows. No 2021 VIX window (database starts 2023). [vix/08_robustness_windows]
- Extreme innovations (|robust z| > 5): 18 Dec 2024, 5 Aug 2024, 5 Nov 2026, 3–4 and 9 Apr 2025, and others. With 10 pulse dummies the half-life moves from 8 to 12 days (refit converged only with more iterations). The exact half-life is specification-sensitive; "about one to two weeks" is the safe statement. [vix/10c_*]

**SQ4 / step 7: forecasts**
- Hold-out (ARIMA(2,0,2)), in VIX points: forecasts 27.2, 26.2, 25.5, 24.8, 24.3 (bending down from 28.44 toward 17.4). Actuals 35.9, 26.6, 26.4, 28.3, 23.8. Day 1 misses (above the 95% interval, upper 31.6); days 2–5 inside. Log-scale RMSE 0.139 vs random walk 0.138 (tie); MAE **0.096 vs 0.112**. Coverage 4/5. The d = 1 alternative ARIMA(1,1,2): RMSE 0.134, MAE 0.090. [vix/07_holdout_*], figure `vix/07_forecast.png`
- Rolling (60 origins, AR(1) fixed at first origin): **beats the random walk at all 5 horizons** in RMSE and MAE. RMSE h = 1: 0.0999 vs 0.1030 (−3.0%); h = 5: 0.1474 vs 0.1557 (−5.3%). Diebold–Mariano: h = 1 **p = 0.024**; h = 2–5 p = 0.18–0.30. Coverage 88–93%. [vix/07_rolling_origin], [vix/10d_diebold_mariano]
- Retry check (more iterations) for the full-sample orders: ARIMA(2,0,2) h = 1 RMSE 0.0988; ARIMA(1,1,2) 0.0992; both beat 0.1030. [vix/07_rolling_optimizer_sensitivity]

**Conclusion to state:** log VIX is **stationary but highly persistent, and mean-reverting** toward ≈ 17. Its forecasts beat the random walk modestly and consistently, which is the opposite of the S&P 500. The gain is small (3–5%) and statistically clear only one day ahead.

---

## 6. Linking the two series (step 8 material)

- **Same-day correlation** between S&P 500 log return and Δ log VIX over 974 training days: **−0.82**. Matches the negative return–VIX relation in Fernandes, Medeiros & Scharth (2014). [vix/11_training_correlation]
- **Hold-out week as a story:** 20 Nov S&P 500 −3.8% while VIX jumps 28.4 → 35.9. Both models miss that day (unforecastable shock; constant-variance intervals too narrow). From 23 Nov the VIX forecast's downward bend matches what happened, while the S&P 500 forecast stays flat at ≈ 0. [vix/11_joint_holdout_week]
- **SQ3 across both:** S&P 500 residuals pass Ljung-Box but fail McLeod–Li → the *size* of returns is predictable. The VIX, the market's forecast of that size, is persistent and predictable. Same phenomenon seen from two sides.
- **Main RQ answer:** direction unpredictable (S&P 500: 0 of 5 robustness tests, never beats benchmark); size partly predictable (VIX: beats benchmark at all horizons, modestly).
- **Optional descriptive point (SQ5, label as rough):** average VIX 17.5 vs S&P 500 realized close-to-close volatility 14.9% a year over the same period: the market's expected volatility sat above what materialized, consistent with a fear (variance risk) premium. Not formally tested.

---

## 7. What we may claim, and what we may not

| Safe to claim | Do NOT claim |
|---|---|
| In this sample, S&P 500 daily returns show no robust linear predictability | "Markets are efficient" in general, or "returns are unpredictable" for all periods |
| The MA(3) lag-3 feature is driven by the April 2025 tariff episode | That MA(3) is wrong to report: it is the correct formal AIC result |
| log VIX is persistent and mean-reverts toward ≈ 17 | An exact half-life: say "about one to two weeks" (7–12 days across specifications) |
| VIX forecasts beat the random walk modestly; significant at h = 1 | That the VIX is "highly predictable" or that this is tradable (the VIX itself cannot be bought) |
| Both series show volatility clustering (McLeod–Li) | Specific GARCH results: GARCH was suggested (step 5d), not fitted |
| The 5-day hold-out illustrates the pattern | Strong conclusions from the 5-day hold-out alone: it is one path; the 60-origin results carry the weight |

---

## 8. Process notes (if the report discusses validation)

- **Independent notebook cross-check** (`analysis/VIX_kelvin.ipynb`): with specifications matched (no constant), its ARMA(1,1) on Δ log VIX and our ARIMA(1,1,1) on log VIX agree to 0.00002 (φ ≈ 0.898, θ ≈ −0.979). The notebook's own reported values (0.862, −0.955) include a constant. Two notebook issues found and documented: hold-out cut twice (forecast 13–19 Nov instead of 20–27 Nov), and over-differencing (an ARIMA with d = 1 applied to Δ² log VIX, i.e. third differences). The MA coefficients ≈ (1 − B)² are the textbook signature of this. [vix/06_crosscheck_teammate], `reports/vix.md` §4
- All 15 repository tests passed on the analysis machine (`reports/sp500.md` §9).

---

## 9. Open items (check before final numbers are quoted)

1. **VIX final model: ARIMA(2,0,2) vs ARMA(1,1). Recommended: switch to ARMA(1,1).** Reasons: ma.L2 not significant (p = 0.41); AIC gap only 0.107 (BIC prefers even simpler AR(1)); near-cancelling AR/MA roots (0.810 vs 0.885) cause the convergence problems (31 of 60 rolling fits needed retries; 2024 window and pulse refit failed at the default limit). If switched, the VIX coefficients, half-life, long-run level, hold-out forecasts and pulse-refit numbers in §5 change and must be re-read from the new tables. The rolling AR(1) results, stationarity, ACF and the overall conclusions do not change.
2. **Optimizer setting:** the rolling code currently skips a whole run if any single fit fails to converge; the planned fix raises the iteration limit for all fits (both series). This should not change S&P 500 results.
3. **Extreme-day list for the VIX** includes 3 Jan 2023, the first residual (a start-up artifact, not a shock); to be excluded.

---

## 10. Figures most worth using

| Point | Figure |
|---|---|
| Returns look like noise; volatility clusters | `figures/sp500/03_log_return.png`, `05_sq_resid_acf_pacf.png` |
| Lag-3 feature is one episode | `figures/sp500/10a_leave_one_month_out.png` |
| Usual vs robust bands | `figures/sp500/10b_robust_acf.png` |
| S&P 500 forecast is flat, misses the shock days | `figures/sp500/07_forecast.png` |
| VIX persistence (slow ACF decay) | `figures/vix/04_acf_pacf_level.png` |
| Shocks fade over ~1–2 weeks | `figures/vix/06_impulse_response.png` |
| VIX forecast bends back toward normal | `figures/vix/07_forecast.png` |
| Spikes and decays (Aug 2024, Apr 2025, Nov 2026) | `figures/vix/01_vix.png` |

---

## 11. Questions the writers are likely to ask

- **Why is MA(3) chosen if we say it isn't real?** The guideline says select by AIC among adequate models; MA(3) wins. The influence check is the deeper validation (steps 5e and 8). Both are reported.
- **Why didn't we fit GARCH?** Beyond the univariate ARIMA syllabus. McLeod–Li tells us it would be the natural next model; we name it as the alternative (step 5d).
- **Why does KPSS reject for the VIX if it's stationary?** KPSS is sensitive to long memory and level shifts (e.g. calm 2024 vs turbulent 2025); ADF's strong rejection of a unit root is the more relevant test for differencing. We still fit d = 1 as the alternative.
- **Why compare AIC only within the same d?** Differencing changes the data the likelihood is computed on, so AICs across different d are not comparable.
- **Why log-scale errors for the VIX?** The model is fitted on log VIX; log errors are approximately percentage errors, so a 3-point miss at VIX 15 and at VIX 30 are not treated alike.
- **Why did both models miss 20 Nov?** It was a market shock; ARIMA intervals assume constant variance, so they are too narrow in turbulent periods. This is exactly what McLeod–Li predicts.
- **Is a 3% RMSE improvement meaningful?** Statistically clear at h = 1 (p = 0.024), not beyond; economically modest. The point is the *contrast*: the S&P 500 models never beat their benchmark.
- **Why 2023–2026 and not longer?** Enough data for precision and two VIX spike cycles, without mixing in the 2020 COVID regime; robustness windows (2021 and 2024 starts) are reported.

---

## 12. References used

- Markowitz, H. (1952). Portfolio Selection. *Journal of Finance*, 7(1), 77–91.
- Cryer, J. D., & Chan, K.-S. (2008). *Time Series Analysis with Applications in R* (2nd ed.), Springer. Ch. 12.
- Box, G. E. P., & Jenkins, G. M. — Box–Jenkins methodology (course text).
- McLeod, A. I., & Li, W. K. (1983). Diagnostic checking ARMA time series models using squared-residual autocorrelations. *Journal of Time Series Analysis*, 4(4), 269–273.
- Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. *Journal of Business*, 53(1), 61–65.
- Fernandes, M., Medeiros, M. C., & Scharth, M. (2014). Modeling and predicting the CBOE market volatility index. *Journal of Banking & Finance*, 40, 1–10.
- Guidolin, M., & Panzeri, G. (2024). Forecasting the CBOE VIX and SKEW indices using HAR models. *Forecasting*, 6(3).
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility (HAR). *Journal of Financial Econometrics*, 7(2), 174–196.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263. Harvey, Leybourne & Newbold (1997) small-sample correction.
- Lo, A. W., & MacKinlay, A. C. (1989); Romano, J. P., & Thombs, L. A. (1996): heteroskedasticity-robust autocorrelation inference.
- Artzner, P., Delbaen, F., Eber, J.-M., & Heath, D. (1999). Coherent measures of risk. *Mathematical Finance*, 9(3).
- Engle (1982) ARCH; Bollerslev (1986) GARCH; Fama (1970) efficient markets (background).
