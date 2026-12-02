"""Project-wide settings. Change values HERE, never inside the analysis scripts,
so the S&P 500 and VIX analyses always use identical settings."""

from pathlib import Path

# --- Paths -------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_DIR = REPO_ROOT / "data" / "snapshot"   # frozen CSVs, committed to git
FIG_DIR = REPO_ROOT / "reports" / "figures"
TABLE_DIR = REPO_ROOT / "reports" / "tables"

# --- Sample window (README section 4.3; pending group vote) ------------------
START_DATE = "2023-01-03"
END_DATE = "2026-11-27"

# --- Evaluation ----------------------------------------------------------------
HOLDOUT = 5                    # guideline: delete the last 5 values, forecast them later
LJUNG_BOX_LAGS = (5, 10, 20)   # guideline 5b: "try several different K"
ALPHA = 0.05                   # significance level for every test
ROLLING_ORIGINS = 60           # README 5.3: rolling-origin evaluation inside the training set
MAX_HORIZON = 5                # forecast horizons 1..5
ACF_LAGS = 40                  # lags shown in ACF / PACF plots

# Coverage checks for the proposed S&P 500 case-study sample.
SP500_EXPECTED_SESSIONS = 980
SP500_HOLDOUT_DATES = ("2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-27")
SP500_ROBUSTNESS_WINDOWS = ("2021-01-01", "2024-01-01")
SP500_ROBUSTNESS_SUPPLEMENT = "sp500_2021_2022"

# --- Series names ------------------------------------------------------------
SERIES = ("sp500", "vix")
