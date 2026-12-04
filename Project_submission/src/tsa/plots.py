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


def robust_acf_plot(table: pd.DataFrame, title: str, path=None):
    """ACF with the usual (constant-variance) band and the variance-robust band.

    `table` is the output of influence.robust_acf.
    """
    fig, ax = plt.subplots(figsize=(10, 3.5))
    lags = table.index.to_numpy()
    ax.vlines(lags, 0, table["acf"], color="tab:blue")
    ax.plot(lags, table["acf"], "o", color="tab:blue", ms=4, label="sample ACF")
    ax.fill_between(lags, -table["band_usual"], table["band_usual"], color="gray", alpha=0.25,
                    step="mid", label="usual band (constant variance)")
    ax.plot(lags, table["band_robust"], "--", color="tab:red", lw=1, label="robust band")
    ax.plot(lags, -table["band_robust"], "--", color="tab:red", lw=1)
    ax.axhline(0, color="black", lw=0.6)
    ax.set(title=title, xlabel="lag")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    return _finish(fig, path)


def month_influence_plot(loo: pd.Series, full_value: float, band: float, title: str, path=None):
    """Lag-k autocorrelation with each calendar month removed (influence.leave_one_month_out)."""
    fig, ax = plt.subplots(figsize=(11, 3.5))
    labels = [str(m) for m in loo.index]
    ax.bar(range(len(loo)), loo.to_numpy(), color="tab:blue", alpha=0.7)
    ax.axhline(full_value, color="black", lw=1, label=f"full sample = {full_value:.3f}")
    ax.axhline(-band, color="gray", ls=":", lw=1, label=f"usual band ±{band:.3f}")
    ax.axhline(band, color="gray", ls=":", lw=1)
    worst = int(np.argmax(np.abs(loo.to_numpy() - full_value)))
    ax.bar([worst], [loo.iloc[worst]], color="tab:red", label=f"without {labels[worst]}")
    step = max(1, len(labels) // 16)
    ax.set_xticks(range(0, len(labels), step), labels[::step], rotation=45, ha="right", fontsize=7)
    ax.set(title=title, ylabel="autocorrelation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    return _finish(fig, path)
