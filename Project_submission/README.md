# Reproduce the S&P 500 and VIX project

Open `SP500_VIX_Analysis.ipynb` for the complete, executed analysis accompanying the STAT4601 Overleaf report. The notebook covers the S&P 500 and log VIX mean models, both Student-t GARCH(1,1) extensions, the VIX HAR benchmark, and their forecast and robustness checks. All Python analysis code and frozen inputs are included. After installing the dependencies, reproduction runs offline.

## Run the analysis

1. Extract the submission folder and open a terminal there. Use Python 3.13. The saved run used Python 3.13.5. Install the dependencies.

   ```sh
   python -m pip install -r requirements.txt
   ```

2. Regenerate the notebook's saved results, CSV tables, and figures.

   ```sh
   python -B reproduce.py
   ```

   In Jupyter, open the notebook from this folder, choose the Python environment used above, and use **Restart Kernel and Run All Cells**. To run in place from a terminal with a working Jupyter kernel, use the following command.

   ```sh
   python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 SP500_VIX_Analysis.ipynb
   ```

3. Check the input validation and the forecast and GARCH result sections. The main datasets each contain 980 shared sessions. The final holdout uses 20, 23, 24, 25, and 27 November 2026. The rolling evaluation uses 60 earlier origins at horizons one through five. A full run can take several minutes, including the simulated VIX intervals and repeated likelihood fits.

## Files

| Path | Contents |
| --- | --- |
| `SP500_VIX_Analysis.ipynb` | Executed notebook with the mean and variance models, the combined comparison, and the supplementary checks |
| `src/tsa/` | Shared Python code for validation, transforms, model fitting, GARCH and HAR estimation, diagnostics, forecasting, influence, and plotting |
| `data/snapshot/sp500.csv` | 980 Yahoo Finance S&P 500 daily OHLC observations |
| `data/snapshot/vix.csv` | 980 Cboe VIX daily OHLC observations |
| `data/snapshot/sp500_2021_2022.csv` | 503 earlier S&P 500 sessions for the 2021-start robustness check |
| `data/snapshot/manifest.json` | Source identifiers, date ranges, and verified SHA-256 checksums |
| `reports/` | Regenerated figures and CSV tables, including a joint forecast comparison under `tables/comparison/` |
| `reproduce.py` | Executes the notebook's Python cells in order and saves their tables, figures, and text outputs inside the notebook |

## Locate the report results

- **Data, transformations, stationarity and identification.** Notebook sections 1–3 show input validation, coverage, Box–Cox estimates, ADF and KPSS results, and ACF/PACF plots.
- **Selected models and diagnostics.** Sections 2–3 show model selection, coefficient estimates, Ljung–Box and McLeod–Li tests, the S&P 500's April 2025 influence, and the VIX impulse response.
- **Fixed-origin and rolling forecasts.** Section 4 shows the report's five-session comparison table, benchmark-relative rolling RMSE, and prospective Diebold–Mariano tests. VIX point forecasts are exponentiated log forecasts.
- **Supplementary results.** Section 5 shows the squared-residual check excluding April 2025, the retrospective VIX rolling results with conditional optimizer retries, and the start-window and pulse refits. The retrospective fits try L-BFGS with 500 iterations after a default convergence failure. They then try Powell from the last estimate if L-BFGS still fails. The results table records both retry counts.
- **Conditional variance.** Section 6 uses the repository's Student-t GARCH(1,1) model for S&P 500 log returns and joint Student-t ARMA(2,2)–GARCH(1,1) for log VIX innovations. It includes constant-variance Student-t benchmarks, standardized-residual checks, the common five-session holdout, 60 rolling origins, HAC intervals for loss differences, and VIX HAR sensitivity. The `reports/tables/*/12_*.csv` and `reports/figures/*/12_*.png` files contain the generated outputs. The VIX multi-step intervals use seeded simulation.

The saved run used statsmodels 0.14.4. The report's original environment used 0.15.0. Optimizer convergence and near-tied AIC values can vary with library versions and numerical backends. In the saved run, one retrospective ARIMA(1,1,2) origin used Powell. That model's one-session RMSE was 0.09921, compared with 0.09918 in the report. The included runner defaults to one thread for OpenBLAS and MKL.

The computed VIX rolling RMSE improvement ranges from 3.0% to 6.3% across the five horizons. The Overleaf conclusion summarizes the improvement as approximately 3–5%. The notebook reports the range directly from the horizon-by-horizon results.

The original Gaussian VIX forecast in section 3 has holdout RMSE 0.13886, as quoted in Overleaf. The repository's GARCH extension also refits that Gaussian model on scaled log VIX and reports 0.13892 in its own holdout table. Both results are retained as computed.
