"""Figures for the report. Every function saves to reports/figures/<series>/ when
`path` is given, so both owners produce figures with the same look."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config


def _finish(fig, path: str | Path | None):
    fig.tight_layout()
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig


def time_plot(x: pd.Series, title: str, ylabel: str = "", path=None):
    """Guideline step 2: the time plot."""
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(x.index, x.to_numpy(), lw=0.8)
    ax.set(title=title, ylabel=ylabel)
    ax.grid(alpha=0.3)
    return _finish(fig, path)


def acf_pacf(x: pd.Series, title: str, lags: int = config.ACF_LAGS, path=None):
    """Guideline step 4: sample ACF (-> MA order) and PACF (-> AR order)."""
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    plot_acf(np.asarray(x.dropna()), lags=lags, ax=axes[0], zero=False)
    plot_pacf(np.asarray(x.dropna()), lags=lags, ax=axes[1], zero=False, method="ywm")
    axes[0].set_title(f"ACF: {title}")
    axes[1].set_title(f"PACF: {title}")
    return _finish(fig, path)


def forecast_plot(history: pd.Series, actual: pd.Series, table: pd.DataFrame, title: str,
                  tail: int = 60, ylabel: str = "", path=None):
    """Guideline step 7: last `tail` training values, forecast with interval, and truth."""
    fig, ax = plt.subplots(figsize=(10, 3.5))
    h = history.iloc[-tail:]
    ax.plot(h.index, h.to_numpy(), lw=0.9, label="training data")
    ax.plot(table["date"], table["actual"], "o-", color="black", label="true (held out)")
    ax.plot(table["date"], table["forecast"], "s--", color="tab:red", label="model forecast")
    ax.fill_between(table["date"], table["lower"], table["upper"], color="tab:red", alpha=0.15,
                    label=f"{int((1 - config.ALPHA) * 100)}% interval")
    ax.plot(table["date"], table["naive"], ":", color="gray", label="naive forecast")
    if not h.empty:
        ax.axvline(h.index[-1], color="0.55", linewidth=0.8, linestyle="--")
    ax.set(title=title, ylabel=ylabel)
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)
    return _finish(fig, path)
