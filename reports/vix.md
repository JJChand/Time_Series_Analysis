# VIX analysis and notebook cross-check / VIX 分析及笔记本复核

**3 January 2023 to 27 November 2026 · 980 trading sessions / 2023 年 1 月 3 日至 2026 年 11 月 27 日 · 980 个交易日**

The independent script and the notebook agree on the stationarity tests and on the notebook’s ARMA coefficients when the specification is matched. The notebook’s forecast cell evaluates **13–19 November**, inside the original training sample. The project hold-out is **20, 23, 24, 25 and 27 November**. On those dates, the script’s primary model had almost the same log-scale RMSE as the random walk. The first-origin AR(1) showed a clearer one-session advantage in the 60-origin evaluation.

独立脚本与笔记本的平稳性检验一致。在模型设定相同的情况下，笔记本的 ARMA 系数也能复现。笔记本的预测单元评估了原训练期内的 **11 月 13 日至 19 日**。项目指定的留出日期为 **11 月 20、23、24、25 和 27 日**。在该留出期内，脚本主模型的对数尺度 RMSE 与随机游走基准接近。60 个起点的滚动评估中，在首个起点选出的 AR(1) 表现出较明确的一步预测优势。

## 1. Input and stationarity / 输入数据与平稳性

I ran `analysis/vix.py` on the frozen Cboe daily close from the verified PostgreSQL export. Its 980 dates match the frozen S&P 500 sample exactly. The script models `ln(VIX)` with 975 training observations through 19 November and five held-out levels. The analyses used Python 3.13 and statsmodels 0.15.0. [VIX data](../data/snapshot/vix.csv) · [Input manifest](../data/snapshot/manifest.json) · [Independent script](../analysis/vix.py)

`analysis/vix.py` 使用已核验的 PostgreSQL 导出中的 Cboe 日收盘点位。980 个交易日与冻结的 S&P 500 样本完全一致。脚本建模对象为 `ln(VIX)`，训练截至 11 月 19 日，共 975 个观测值，另外保留五个对数点位用于评估。运行环境为 Python 3.13 和 statsmodels 0.15.0。

| Training series / 训练序列 | ADF statistic / 统计量 | ADF p | KPSS statistic / 统计量 | KPSS p |
|---|---:|---:|---:|---:|
| VIX close / VIX 收盘点位 | −5.918 | 2.55 × 10⁻⁷ | 0.4754 | 0.0472 |
| ln(VIX) / 对数 VIX | −5.414 | 3.17 × 10⁻⁶ | 0.5799 | 0.0245 |
| Δ ln(VIX) / 对数 VIX 一阶差分 | −13.319 | 6.53 × 10⁻²⁵ | 0.0720 | ≥0.10 |

ADF rejects a unit root in log VIX, while KPSS also rejects level stationarity. The log-level ACF is 0.923 at lag 1 and 0.715 at lag 5. The script uses `d = 0` as its primary family under its stated ADF rule and retains `d = 1` as a sensitivity check. Both tests support stationarity after one difference. Box–Cox λ is −1.443 in both runs. The notebook reports the original input length, while the script’s `n` counts the observations used by the ADF regression after lagging. [Stationarity results](tables/vix/02_stationarity.csv) · [ACF/PACF](tables/vix/04_acf_pacf.csv)

ADF 拒绝对数 VIX 存在单位根，但 KPSS 同时拒绝水平平稳。对数点位的 ACF 在第 1 阶为 0.923，在第 5 阶仍为 0.715。按照事先设定的 ADF 规则，脚本以 `d = 0` 为主，并保留 `d = 1` 作敏感性对照。一阶差分后，两项检验均支持平稳。两次运行的 Box–Cox λ 均为 −1.443。笔记本报告原始输入长度，脚本的 `n` 则是扣除滞后项后实际进入 ADF 回归的观测数。

## 2. Model fit and residuals / 模型拟合与残差

| Model on ln(VIX) / 对数 VIX 模型 | AIC | BIC | Ljung–Box p at K = 5, 10, 20 / 残差检验 p 值 |
|---|---:|---:|---|
| **ARIMA(2,0,2)**, primary / 主模型 | **−2214.836** | −2185.541 | 0.714, 0.533, 0.814 |
| ARIMA(1,0,1) | −2214.729 | −2195.199 | 0.860, 0.631, 0.743 |
| AR(1) | −2213.048 | **−2198.401** | 0.517, 0.498, 0.638 |
| **ARIMA(1,1,2)**, alternative / 差分备选 | **−2210.916** | −2191.390 | 0.875, 0.633, 0.721 |

Compare AIC within the same `d`. ARIMA(2,0,2) leads its nearest `d = 0` competitor by just 0.107 AIC units, and BIC favors AR(1) within that family. Both selected models pass the three mean-residual checks. McLeod–Li rejects at every tested lag for both models. For the primary model, its p-values range from 3.26 × 10⁻¹³ to 2.95 × 10⁻⁸, so the Gaussian intervals warrant caution. Adding a third MA term raises AIC by 5.56, and the extra-AR-term fit did not converge on the default iteration budget. [Candidates](tables/vix/05_candidate_models.csv) · [Residual tests](tables/vix/06_residual_diagnostics.csv) · [Overfitting checks](tables/vix/05c_overfit_check.csv)

AIC 在相同 `d` 的模型内比较。ARIMA(2,0,2) 比同组第二名的 AIC 仅低 0.107，而该组的 BIC 更支持 AR(1)。两个入选模型均通过三项均值残差检验。两者的 McLeod–Li 检验在所有测试阶数上均拒绝原假设。主模型的 p 值介于 3.26 × 10⁻¹³ 与 2.95 × 10⁻⁸ 之间，因此应谨慎解读高斯预测区间。加入第 3 阶 MA 项令 AIC 上升 5.56，增加 AR 项的模型在默认迭代上限内未收敛。

The primary fit’s impulse response first falls below half its initial size after eight sessions. Its estimated long-run log level corresponds to 17.36 VIX points after exponentiation. The 2024-start window selects ARIMA(2,0,1). The fixed ARIMA(2,0,2) refit for that window hits the default iteration limit and converges when given a higher budget. The ten-pulse refit also converges with the higher budget and changes the half-life from eight to twelve sessions. Both checks show that the exact half-life depends on the specification. The 2021-start VIX check requires an earlier snapshot. [Impulse response](figures/vix/06_impulse_response.png) · [Window checks](tables/vix/08_robustness_windows.csv) · [Default pulse fits](tables/vix/10c_pulse_dummy_refit.csv)

主模型的脉冲响应在第八个交易日首次降至初始幅度的一半以下。估计的长期对数点位取指数后为 17.36 个 VIX 点。以 2024 年为起点时，重选模型为 ARIMA(2,0,1)。固定阶数 ARIMA(2,0,2) 的重估触及默认迭代上限，提高上限后收敛。加入 10 个脉冲虚拟变量的重估同样在提高上限后收敛，半衰期从 8 日变为 12 日。这说明具体的半衰期估计对模型设定敏感。2021 年起始的 VIX 检验需要更早的冻结样本。

## 3. Five-session forecast and rolling evaluation / 五日预测与滚动评估

| Fixed-origin forecast / 固定起点预测 | RMSE, ln(VIX) / 对数尺度 | MAE, ln(VIX) / 对数尺度 | Inside nominal 95% interval / 落入名义区间 |
|---|---:|---:|---:|
| ARIMA(2,0,2) | 0.13886 | 0.09559 | 4/5 |
| ARIMA(1,1,2) | **0.13408** | **0.08950** | 4/5 |
| Random walk / 随机游走 | 0.13847 | 0.11154 | — |

Both models forecast a decline from the 19 November close of 28.44 VIX points. They miss the first-day jump to 35.89, above both intervals. The primary model has lower MAE and slightly higher RMSE than the benchmark, which penalizes that initial miss more heavily. The differenced alternative has the lowest errors in this one five-session path. Forecasts exponentiated into VIX points are conditional medians under the fitted log-scale model. [Primary forecasts](tables/vix/07_holdout_forecast_primary.csv) · [Alternative forecasts](tables/vix/07_holdout_forecast_alternative.csv) · [Accuracy](tables/vix/07_holdout_accuracy.csv)

两个模型都预测 VIX 将从 11 月 19 日的 28.44 点回落，但首日实际跳升至 35.89 点，超出两个区间。主模型的 MAE 低于基准，但 RMSE 略高，因为 RMSE 对首日的大误差惩罚更重。差分备选模型在这一次五日预测中误差最低。对数尺度预测取指数后，为模型下原始点位的条件中位数。

![Five-session log VIX forecast with actual values and prediction interval / 五日对数 VIX 预测、实际值与预测区间](figures/vix/07_forecast.png)

| Horizon / 步长 | First-origin AR(1) RMSE / 首个起点选出的模型 | Random-walk RMSE / 随机游走 | Diebold–Mariano p |
|---:|---:|---:|---:|
| 1 | 0.09986 | 0.10297 | 0.024 |
| 2 | 0.12131 | 0.12799 | 0.177 |
| 3 | 0.13042 | 0.13878 | 0.270 |
| 4 | 0.13606 | 0.14522 | 0.297 |
| 5 | 0.14743 | 0.15566 | 0.197 |

The script fits AR(1) at each of 60 expanding-window origins inside the training sample. The ADF rule also selects `d = 0` when applied at the first origin alone (p = 7.25 × 10⁻⁷). The baseline uses the last available log VIX at each origin. AR(1) has lower RMSE at every horizon, with a nominal 5% Diebold–Mariano result at horizon 1 only. The S&P 500 rolling models had higher RMSE than their zero-return benchmark at every horizon. This comparison concerns improvement against each series’ benchmark because the forecast targets have different units. [Rolling VIX metrics](tables/vix/07_rolling_origin.csv) · [Loss tests](tables/vix/10d_diebold_mariano.csv) · [S&P 500 report](sp500.md)

脚本在训练期内的 60 个扩展窗口起点分别估计 AR(1)。仅使用首个起点可见的样本时，ADF 规则同样选择 `d = 0`（p = 7.25 × 10⁻⁷）。各起点的基准为最后一个可见的对数 VIX。AR(1) 在每个步长的 RMSE 均较低，Diebold–Mariano 检验仅在第 1 步达到名义 5% 水平。S&P 500 的滚动模型则在所有步长的 RMSE 高于零收益率基准。由于预测对象的单位不同，这里比较的是各序列相对于自身基准的表现。

The standard script skips both full-training orders in the rolling exercise when a fit hits the 50-iteration limit. In a separate check, I retried only those fits with a 500-iteration limit and recovered all 60 origins for both orders. ARIMA(2,0,2) needed 31 retries and ARIMA(1,1,2) needed one. Their one-step RMSEs were 0.09883 and 0.09918, respectively, versus 0.10297 for the random walk. The paired comparison between these orders had p ≥ 0.054 at all five horizons. These orders were chosen using the full training period, so the retry comparison is retrospective. [Optimizer sensitivity](tables/vix/07_rolling_optimizer_sensitivity.csv)

默认脚本在滚动评估中遇到 50 次迭代上限后，会跳过两个全训练期阶数的整组结果。补充检验仅对触及上限的拟合将迭代上限提高至 500 次，随后两个阶数均获得完整的 60 个起点。ARIMA(2,0,2) 有 31 个起点需要重试，ARIMA(1,1,2) 有 1 个。其一步 RMSE 分别为 0.09883 和 0.09918，随机游走基准为 0.10297。两模型的配对比较在五个步长上均为 p ≥ 0.054。两个阶数均利用全训练期选择，因此重试比较属于回顾性检验。

## 4. What the notebook reproduces and what needs revision / 笔记本可复现结果与待修订项

The notebook imported the same 980 observations in the replay. Its Box–Cox and stationarity results reproduced, along with the reported ARMA(1,1) on `Δ ln(VIX)`. The script’s built-in coefficient table compares a no-drift integrated model with the notebook’s constant-included regression on differences. The following independent fits show the effect of matching the deterministic term. The two no-drift fits agree to within 0.00002 on each coefficient. [Notebook](../analysis/VIX_kelvin.ipynb) · [Built-in cross-check](tables/vix/06_crosscheck_teammate.csv)

笔记本复跑时使用了相同的 980 个观测值。Box–Cox、平稳性检验及 `Δ ln(VIX)` 上的 ARMA(1,1) 均复现成功。脚本的内置系数表将无漂移的积分模型与笔记本在差分序列上含常数项的模型相比较。以下独立拟合说明匹配确定性项的重要性。两个无漂移设定的对应系数差均小于 0.00002。

| Same training dates, matched specifications / 相同训练日期与对应设定 | AR(1) coefficient / 系数 | MA(1) coefficient / 系数 |
|---|---:|---:|
| Notebook replay, ARMA(1,1) on Δ ln(VIX), constant / 笔记本复跑，差分含常数项 | 0.862117 | −0.954726 |
| Independent ARMA(1,1) on Δ ln(VIX), no constant / 独立差分拟合，无常数项 | 0.897873 | −0.979160 |
| Script check, ARIMA(1,1,1) on ln(VIX), no drift / 脚本对数点位拟合，无漂移 | 0.897858 | −0.979151 |

| Finding / 发现 | Effect and repair / 影响及修订方法 |
|---|---|
| **Second hold-out split / 重复划分留出期** | The input is already cut at 19 November, and the forecast cell removes five more observations. It evaluates 13–19 November and tests an order selected using those same dates. Split the full series once, then forecast the five project dates from 19 November. / 输入序列已截断至 11 月 19 日，预测单元又切掉最后五个观测，评估变为 11 月 13–19 日，且这些日期曾参与阶数选择。应对完整序列划分一次，从 11 月 19 日起点预测项目指定的五日。 |
| **Excess differencing and different forecast target / 过度差分及目标不一致** | The notebook passes `Δ² ln(VIX)` to an ARIMA with `d = 1`, so the ARMA dynamics apply to a third difference. The matching script order `(1,1,2)` is fitted to `ln(VIX)`, with one difference in total. Score both on log levels and use the last log level as the random-walk benchmark. If modelling first differences, cumulate their forecasts from the last observed level before scoring. / 笔记本对已二阶差分的序列再用 `d = 1`，等效为对三阶差分拟合 ARMA。脚本的 `(1,1,2)` 使用对数点位作输入，总共只差分一次。两种方法应在对数点位尺度评分，并用最后一个对数点位作为随机游走基准。若拟合一阶差分，应从最后观测点位累加预测再评分。 |
| **Residual p-values / 残差检验 p 值** | The notebook’s Ljung–Box uses `model_df = 0`. Accounting for the two ARMA terms changes K = 5 from 0.9438 to 0.7504 on the replicated fit. The result still fails to reject. Use `model_df = p + q` for the mean-residual check and exclude initialization residuals for integrated fits. / 笔记本的 Ljung–Box 使用 `model_df = 0`。扣除两项 ARMA 参数后，复现模型在 K = 5 时的 p 值从 0.9438 变为 0.7504，仍未拒绝原假设。应在均值残差检验中使用 `model_df = p + q`，对积分模型剔除初始化阶段的残差。 |
| **Date parsing and API compatibility / 日期解析及接口兼容** | The notebook reads date strings. Its chart formats categorical positions as calendar dates and displays 1970–1972 for the 2023–2026 sample. Its forecast cell also raises `No supported index is available` in statsmodels 0.15.0. Parse dates for plots and keep a positional index when fitting and forecasting. A temporary replay with only the fitting-index change reproduced the original forecast outputs. / 笔记本将日期读为字符串。绘图时把分类坐标当日历日期，导致 2023–2026 年的数据被标为 1970–1972 年。statsmodels 0.15.0 下预测单元也会报 `No supported index is available`。绘图时应解析为日期，拟合和预测时采用位置索引。临时复跑仅调整拟合索引，即复现了原预测输出。 |
| **Forecast evaluation scope / 预测评估范围** | The notebook reports five rolling one-step forecasts and no prediction intervals. To compare with the project, report the five fixed-origin forecasts with 95% intervals, then evaluate 60 origins at horizons 1–5 inside training. / 笔记本只给出五个滚动一步预测，且没有预测区间。为与项目比较，应给出固定起点的五步预测和 95% 区间，再在训练期内对 60 个起点评估第 1 至 5 步。 |

As a date-and-target check, I also used the replicated notebook ARMA(1,1) on all 974 training differences, accumulated its five forecasts from the 19 November log level, and scored the project dates. Its log-level RMSE was **0.13417**, versus **0.13847** for the random walk. This validates the corrected comparison on that week and differs from the notebook’s reported 0.11798 RMSE on changes during the earlier week.

为核对日期与预测目标，我还用复现的笔记本 ARMA(1,1) 拟合全部 974 个训练差分，从 11 月 19 日对数点位累加五步预测，再对项目指定日期评分。其对数点位 RMSE 为 **0.13417**，随机游走为 **0.13847**。这验证了该周按统一口径比较的结果。笔记本报告的 0.11798 则是前一周对数变化的 RMSE。

## Reproduce / 复现

Run from the repository root. The notebook expects a file named `vix.csv` in its working directory. The cross-check used a temporary copy of the notebook and the frozen CSV. / 在仓库根目录运行以下命令。笔记本要求工作目录内有名为 `vix.csv` 的文件。复核使用了笔记本及冻结数据的临时副本。

```text
python -m pip install -r requirements.txt
python analysis/vix.py
python -m pytest -q
```
