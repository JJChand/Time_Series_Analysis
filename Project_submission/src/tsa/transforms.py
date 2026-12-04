"""Turning prices into the series we model (README 4.1 and the FAQ in section 0)."""

import numpy as np
import pandas as pd


def log_return(close: pd.Series, scale: float = 100.0) -> pd.Series:
    """Daily log return in %: r_t = 100 * (ln P_t - ln P_{t-1}).

    This is the first difference of log price, i.e. the course's
    "take logs, then difference" transformation. The first value is lost.
    """
    return (scale * np.log(close).diff()).dropna().rename("log_return")


def log_level(x: pd.Series, name: str | None = None) -> pd.Series:
    """ln(x). Used for the VIX to stabilize its variance (Box-Cox lambda near 0)."""
    return np.log(x).rename(name or f"log_{x.name}")


def parkinson_variance(high: pd.Series, low: pd.Series) -> pd.Series:
    """Daily Parkinson (1980) variance estimate: [ln(H/L)]^2 / (4 ln 2).

    Uses the intraday range, so it is less noisy than the squared close-to-close
    return. It ignores overnight gaps, so it slightly underestimates variance.
    Units: (log-return)^2 per day, not in %.
    """
    return (np.log(high / low) ** 2 / (4 * np.log(2))).rename("parkinson_var")


def parkinson_vol_annualized(high: pd.Series, low: pd.Series, periods: int = 252) -> pd.Series:
    """Parkinson volatility in annualized %, the same units as the VIX (optional SQ5)."""
    return (100 * np.sqrt(periods * parkinson_variance(high, low))).rename("parkinson_vol_ann")
