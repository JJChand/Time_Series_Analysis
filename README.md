# Time_Series_Analysis

> **Status: DRAFT proposal, waiting for the group's final decision.**
> Items marked 🔲 in [Open decisions](#8-open-decisions-for-the-group) still need a group vote.

**Working title:** *Is market risk more predictable than market returns? A Box–Jenkins comparison of the S&P 500 and the VIX*

---

## Contents
0. [Glossary (read this first if you're new to finance)](#0-glossary-read-this-first-if-youre-new-to-finance)
1. [Motivation: why most stock projects are limited](#1-motivation-why-most-stock-projects-are-limited)
2. [Main research question](#2-main-research-question)
3. [Scope](#3-scope)
4. [Data](#4-data)
5. [Methodology (mapped to the course guidelines)](#5-methodology-mapped-to-the-course-guidelines)
6. [Expected findings](#6-expected-findings)
7. [Related research](#7-related-research)
8. [Open decisions for the group](#8-open-decisions-for-the-group)

---

## 0. Glossary (read this first if you're new to finance)

| Term | Plain-language meaning |
|---|---|
| **Stock index** | One number that summarizes the prices of many companies, like an "average price" of the market. |
| **S&P 500** | The index of 500 large US companies. It is the most common measure of "the US stock market". Ticker: `^GSPC`. |
| **Dow Jones (DJI) / NASDAQ** | Other US indices: 30 big companies, and tech-heavy companies respectively. They move very closely with the S&P 500. |
| **Return** | The day's percentage change in price. We use the *log return* `r_t = 100 · ln(P_t / P_{t-1})`, which is almost the same as the % change but has nicer math properties. |
| **Volatility** | How much prices swing up and down, whatever the direction. High volatility = big swings = more risk. |
| **VIX** | The "fear index". It is computed from S&P 500 option prices and shows how much volatility traders **expect** over the next 30 days (in annualized %). VIX ≈ 15 is calm; VIX > 30 is stress. Ticker: `^VIX`. |
| **Implied vs. realized volatility** | *Implied* = what the market **expects** (the VIX). *Realized* = what **actually happened** (measured from past prices). |
| **OHLC(V)** | Daily Open, High, Low, Close prices (and Volume). |
| **Efficient market** | The idea that past prices can't predict future returns, because any predictable pattern gets traded away. |
| **Volatility clustering** | Big moves tend to follow big moves, and calm days follow calm days. The *direction* is random, but the *size* is not. |
| **Mean reversion** | After a spike, a series tends to drift back to its normal level. |

---

## 1. Motivation: why most stock projects are limited

### What a typical stock project looks like
Most course projects on stocks take a price series, difference it, fit ARIMA, and forecast. With the S&P 500 this almost always ends the same way:

```mermaid
flowchart LR
    A["S&P 500 price<br/>(non-stationary)"] -->|"take log, then difference"| B["Daily returns"]
    B -->|"ACF / PACF"| C["Almost no significant lags"]
    C --> D["Model ≈ ARIMA(0,1,0)<br/>= random walk"]
    D --> E["Forecast = flat line<br/>'markets are efficient'"]
```

| Limitation | Why it's a problem for our project |
|---|---|
| **Predictable conclusion** | "Returns are white noise / random walk" is already well known. It's correct, but adds no insight. |
| **Empty model-building steps** | Guideline steps 4–6 (identify the model from the ACF/PACF, overfitting, AIC) become trivial when every lag is insignificant. |
| **Uninformative forecasts** | A 5-day forecast that is just a flat line can't be meaningfully compared with the true values. |
| **Redundant indices** | Analyzing the S&P 500, Dow *and* NASDAQ separately repeats the same random-walk result three times. They move almost together. |
| **Ignores the variance** | Passing Ljung-Box on residuals only checks the *mean*. Stock returns still have strong structure in their *variance* (volatility clustering), which typical projects never test. |

### Our angle: the structure is in the *risk*, not the *price*
Returns are unpredictable in **direction** but predictable in **size**. The VIX is the market's own forecast of that size. So we can compare two series with **one shared origin and opposite predictability**:

```mermaid
flowchart LR
    SPX["S&P 500 price"] -->|"daily % change"| R["Returns<br/>(direction: unpredictable)"]
    R -->|"size of the change"| RV["Realized volatility<br/>(size: predictable?)"]
    OPT["S&P 500 options"] -->|"Cboe formula"| VIX["VIX<br/>(market's forecast of volatility)"]
    VIX -. "compare: expected vs. actual" .- RV
```

This makes every guideline step meaningful: the VIX has real ARMA structure to identify, a real stationarity judgment to make, and forecasts that bend back toward a long-run level instead of staying flat.

---

## 2. Main research question

> **Main RQ:** Is market risk (VIX) more predictable than market returns (S&P 500), and what kind of time-series structure explains the difference?

| Sub-question | Guideline step | What we check |
|---|---|---|
| **SQ1.** What transformation makes each series stationary? | 2–3 | S&P 500: log, then difference. VIX: log, then decide whether differencing is needed (borderline case, see §5). |
| **SQ2.** Does the VIX have short memory (ACF dies out quickly, so ARMA fits) or long memory (ACF decays slowly)? | 4–5 | Shape of the ACF; Ljung-Box at small vs. large K. |
| **SQ3.** Is a model that passes Ljung-Box really adequate? | 5b–5e | Ljung-Box on **squared** residuals (McLeod–Li test) to detect volatility clustering. |
| **SQ4.** Do the two series produce different *kinds* of forecasts? | 7 | Flat forecast (S&P 500) vs. forecast that moves back toward a long-run level (VIX); comparison with a naive "tomorrow = today" forecast. |

---

## 3. Scope

| In scope | Out of scope (and why) |
|---|---|
| Two series: **S&P 500** and **VIX** | DJI and NASDAQ: they move almost together with the S&P 500, so they would repeat its result without adding insight. They may get a one-paragraph robustness check at most. |
| Univariate Box–Jenkins (ARIMA) modelling, as the course requires | Multivariate models (VAR), machine learning (LSTM etc.): beyond the course, and harder to interpret |
| Diagnostic check for volatility clustering (McLeod–Li) | Full GARCH modelling: an **optional bonus** only (see §5.4) |
| Daily data, 2023–2026 | Intraday (5-minute) data: not freely available, not needed |
| Statistical forecasting accuracy | Trading strategies and profitability claims |

---

## 4. Data

### 4.1 Which columns we use

| Column | Use? | Role |
|---|---|---|
| **Close** | ✅ Required | S&P 500 → log return `r_t`; VIX → `ln(VIX_t)`. These are the two main series. |
| **High, Low** | ✅ Recommended | S&P 500 realized-volatility proxy (Parkinson estimator, below). |
| **Open** | ⚪ Optional | Only if we use the Garman–Klass estimator instead of Parkinson. |
| **Volume** | ❌ Drop | The VIX is a calculated index, not a traded asset, so it has no real volume. Univariate ARIMA doesn't use volume anyway. |

**Conclusion: OHLCV is more than sufficient. Close alone runs the whole core pipeline; High/Low adds the "realized" side.**

**Parkinson realized-volatility proxy (S&P 500):**

$$\hat\sigma^2_t = \frac{\left[\ln(H_t / L_t)\right]^2}{4\ln 2}$$

*Why:* the close-to-close squared return `r_t²` uses one number per day and is very noisy. The daily high–low range uses the whole day's path, so it's a much more efficient measure. *Limitation:* it ignores overnight gaps, so it slightly underestimates volatility.

> ⚠️ **Use the VIX Close, not the VIX High.** On 5 Aug 2024 the VIX printed a pre-market high of 65.73 but closed at 38.57. Pre-market VIX values can be distorted by thin option quotes (BIS, 2024).

### 4.2 Sources

| Series | Source | Notes |
|---|---|---|
| VIX | [Cboe official historical data](https://www.cboe.com/tradable_products/vix/vix_historical_data/) | Daily; Close from 1990, OHLC from 1992 |
| VIX (backup) | FRED series `VIXCLS` | Close only |
| S&P 500 | Yahoo Finance `^GSPC` (via `yfinance` / `quantmod`) | OHLC |

### 4.3 Sample window and size

**Why the window matters: three forces pull in different directions.**

1. **More data = more precision.** The ACF significance band is ±1.96/√n:

   | n | ACF band | What we can detect |
   |---|---|---|
   | 250 (1 yr) | ±0.124 | Only strong autocorrelation |
   | **≈980 (4 yrs)** | **±0.063** | Volatility clustering clearly |
   | 4,000 (16 yrs) | ±0.031 | Even tiny return autocorrelations |

2. **Longer data = more risk that the "rules" change.** ARIMA assumes one fixed set of parameters for the whole sample. A long window mixes different market regimes, e.g. the 2008 crisis (VIX peak ≈ 80) and the 2020 COVID crash (VIX peak ≈ 83).

3. **Mean reversion needs time to be seen.** If `ln(VIX)` behaves like AR(1) with coefficient φ, a shock halves after `h = ln(0.5) / ln(φ)` days:

   | φ (illustrative) | Half-life h |
   |---|---|
   | 0.95 | ≈ 13.5 trading days |
   | 0.98 | ≈ 34 trading days (~1.5 months) |

   To tell "mean-reverting" apart from "random walk", the sample needs **many half-lives and several spike-and-decay cycles**. Otherwise the ADF test has too little power.

**Proposal: daily data, 3 Jan 2023 – 27 Nov 2026, n ≈ 980 trading days.**

| Option | Window | n | Verdict |
|---|---|---|---|
| Short | 2025 – now | ~480 | Only one spike, so mean reversion is weakly identified |
| **Proposed** | **2023 – now** | **~980** | **Two major spikes, one regime, enough power** |
| Long | 2010 – now | ~4,000 | Robustness check only; includes the COVID regime break |

Why 2023 onward works well:
- It contains **two clean spike-and-decay events**: Aug 2024 (close 38.57) and Apr 2025 (close ≈ 52, the highest since April 2020, then back below 20 in under 100 days).
- The **calm baseline is stable**: the average VIX in 2024 was 15.61.
- It **leaves out the 2020 crash**, which would dominate the variance.

**Train / test split** (per the guideline, the last 5 values are held out):

| Set | Dates | n |
|---|---|---|
| Training | 3 Jan 2023 – 19 Nov 2026 | ≈ 975 |
| Hold-out (forecast check) | 20, 23, 24, 25, 27 Nov 2026 | 5 |

> Note: 26 Nov 2026 is Thanksgiving (market closed), and 27 Nov is a half-day session.

### 4.4 Data hygiene checklist
- [ ] Inner-join the S&P 500 and VIX on date, so both use the same trading days
- [ ] Check for missing values, zeros and duplicate dates
- [ ] Save **one frozen CSV snapshot**, with its download date in the filename, so everyone uses identical data
- [ ] Record the data source and download date in the report

---

## 5. Methodology (mapped to the course guidelines)

### 5.1 Pipeline (run once per series)

```mermaid
flowchart TD
    S1["1. Background"] --> S2["2. Time plot<br/>+ Box-Cox + ADF/KPSS"]
    S2 --> S3["3. Transform to stationary<br/>(log / difference)"]
    S3 --> S4["4. Identify candidate orders<br/>from ACF (→ MA) and PACF (→ AR)"]
    S4 --> S5a["5a. Estimate by MLE"]
    S5a --> S5b["5b. Ljung-Box, K = 5, 10, 20<br/>+ McLeod-Li on squared residuals"]
    S5b --> S5c["5c. Overfitting check<br/>(add one AR and one MA term)"]
    S5c -->|"inadequate"| S5d["5d-e. Propose and check<br/>alternative models"]
    S5d --> S5b
    S5c -->|"adequate"| S6["6. Select by AIC<br/>(BIC as cross-check)"]
    S6 --> S7["7. Forecast 5 steps<br/>vs. true values and naive forecast"]
    S7 --> S8["8. Insights"]
```

### 5.2 Step-by-step with engineering justification

| Guideline step | What we do | Why (engineering justification) |
|---|---|---|
| **2. Stationarity check** | Time plot; Box–Cox λ; **both** ADF and KPSS | ADF's null hypothesis is "unit root" and KPSS's null is "stationary". Using both protects us when one test is inconclusive, which is likely for the VIX. |
| **2. Transformation** | `log` for both series | The VIX is right-skewed and swings more when its level is high; we expect a Box–Cox λ near 0, which means a log. For the S&P 500, the log turns % changes into differences. |
| **3. Stationary series** | S&P 500: `r_t = 100·Δln P_t`. VIX: `ln(VIX_t)`, fitted **both** undifferenced (ARMA) **and** differenced (ARIMA(p,1,q)) | The VIX is mean-reverting but close to a unit root. Fitting both versions and comparing them turns a judgment call into evidence. |
| **4. Identification** | ACF → MA order; PACF → AR order | Standard Box–Jenkins. Candidates for log VIX: AR(1), ARMA(1,1), ARIMA(1,1,1). The last one has precedent in the literature (Ahoniemi, 2008). |
| **5a. Estimation** | Maximum likelihood | Efficient, gives standard errors, and is required for AIC. |
| **5b. Ljung-Box** | K = 5, 10, 20 | Small K checks short-range fit; large K exposes **long memory** that a low-order ARMA misses. |
| **5b+ (extension)** | **McLeod–Li** test (Ljung-Box on squared residuals) | Checks the *variance*, not just the mean. We expect S&P 500 residuals to pass Ljung-Box but fail McLeod–Li. |
| **5c. Overfitting** | Fit ARMA(p+1,q) and ARMA(p,q+1) | If the extra coefficient is insignificant and AIC doesn't improve, the original model is adequate. |
| **5d–e. Alternatives** | Higher-order AR; ARIMA vs. ARMA for the VIX | Directly tests the long-memory vs. short-memory question (SQ2). |
| **6. Selection** | AIC, with BIC as a cross-check | AIC is the course standard; BIC penalizes extra parameters more and guards against overfitting. |
| **7. Forecast** | 5-step forecast with 95% intervals; RMSE/MAE vs. naive forecast (`ŷ_{t+h} = y_t`) | A model that can't beat the naive forecast isn't useful. That is an honest result in itself. |

### 5.3 Strengthening the forecast comparison (recommended)
The required 5-day hold-out gives just **one** forecast path, which is anecdotal. We will also do a **rolling-origin evaluation**: repeat the 1–5 step forecast from each of the last ~60 trading days and average the errors at each horizon. This turns step 7 from one comparison into real evidence.

Robustness check: refit the final models on 2021–2026 and on 2024–2026. Stable orders and coefficients support our conclusion; unstable ones are themselves a finding for step 8.

### 5.4 Optional bonus (beyond the syllabus)
| Extension | Idea | Reference |
|---|---|---|
| HAR model for log VIX | A linear regression on yesterday's value plus the past-week and past-month averages. A simple way to capture long memory. | Corsi (2009) |
| GARCH(1,1) on S&P 500 returns | Models the volatility clustering that McLeod–Li detects | Bollerslev (1986) |
| Implied vs. realized volatility | Compare the VIX with Parkinson volatility. The gap is the "variance risk premium". | Bollerslev, Tauchen & Zhou (2009) |

### 5.5 Software
| | R | Python |
|---|---|---|
| Data | `quantmod` | `yfinance`, `pandas` |
| ARIMA / ACF / Ljung-Box | `forecast`, `stats` | `statsmodels` |
| ADF / KPSS | `tseries` | `statsmodels.tsa.stattools` |
| McLeod–Li | `TSA::McLeod.Li.test` | `statsmodels` `acorr_ljungbox` on squared residuals |
| GARCH (bonus) | `rugarch` | `arch` |

---

## 6. Expected findings
*These are hypotheses to test, not results.*

| | S&P 500 returns | log VIX |
|---|---|---|
| Stationary after… | log + 1st difference | log (differencing: to be decided by ADF/KPSS + model comparison) |
| ACF shape | ≈ no significant lags | Slow decay (persistent) |
| Likely model | ARMA(0,0) or a weak AR(1)/MA(1) | AR(1) / ARMA(1,1) / ARIMA(1,1,1) |
| Ljung-Box on residuals | Pass | Pass at small K, possibly fail at large K (long memory) |
| McLeod–Li (squared residuals) | **Fail**: volatility clustering | — |
| 5-step forecast | Flat line, widening interval | Bends back toward the long-run mean |
| Story | "Direction is unpredictable" | "Risk is partly predictable and mean-reverting" |

---

## 7. Related research

| Paper | Key point for us |
|---|---|
| Fernandes, Medeiros & Scharth (2014), *Journal of Banking & Finance* 40, 1–10. [doi:10.1016/j.jbankfin.2013.11.004](https://doi.org/10.1016/j.jbankfin.2013.11.004) | The **core reference**. The VIX shows long-range dependence; HAR models handle it about as well as ARFIMA; the VIX moves opposite to S&P 500 returns. |
| Guidolin & Panzeri (2024), "Forecasting the CBOE VIX and SKEW Indices Using HAR Models", *Forecasting* 6(3). [doi:10.3390/forecast6030040](https://doi.org/10.3390/forecast6030040) | A simple HAR is very hard to beat for out-of-sample VIX forecasting, which supports keeping models simple. |
| Kilic (2025), FEDS Working Paper 2025-061, Federal Reserve Board. [link](https://www.federalreserve.gov/econres/feds/files/2025061pap.pdf) | Realized volatility is highly persistent with long memory. Compares HAR, ARFIMA, regime-switching and machine-learning models. |
| Todorov & Vilkov (2024), "Anatomy of the VIX spike in August 2024", *BIS Bulletin* 95. [link](https://www.bis.org/publ/bisbull95.htm) | Explains why the VIX High can be unreliable (our data-cleaning choice). |
| Aalto University master's thesis (recent), one-day-ahead VIX forecasting, 2020–2024. [link](https://sal.aalto.fi/publications/pdf-files//theses/mas/tvii26_public.pdf) | Similar scope to ours: ARIMA, GARCH and HAR vs. machine learning on public daily data. |
| "Forecasting and Analysis of CSI 300 and S&P 500 Based on ARMA and GARCH" (2023), [arXiv:2312.14162](https://arxiv.org/abs/2312.14162) | Example of the *typical* approach (ARMA → ARCH effect → GARCH) that we build beyond. |
| Ahoniemi (2008), *Modeling and forecasting the VIX index* | Uses ARIMA(1,1,1) for the VIX, one of our candidate models. |

**Classic background:** Box & Jenkins (time-series methodology) · Fama (1970), efficient markets · Engle (1982), ARCH · Bollerslev (1986), GARCH · Corsi (2009), HAR.

---

## 8. Open decisions for the group

| # | Decision | Proposal | Status |
|---|---|---|---|
| 1 | Which series | S&P 500 + VIX | 🔲 vote |
| 2 | Include NASDAQ/DJI? | Only as a one-paragraph robustness check | 🔲 vote |
| 3 | Window | 2023-01-03 → 2026-11-27 (n ≈ 980) | 🔲 vote |
| 4 | Frequency | Daily | 🔲 vote |
| 5 | Language | R or Python | 🔲 vote |
| 6 | Bonus extensions | Parkinson volatility + McLeod–Li (core); HAR/GARCH (if time allows) | 🔲 vote |
| 7 | Data snapshot owner | One person downloads and freezes the CSV | 🔲 assign |
