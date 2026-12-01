"""Data loading.

Workflow (README section 9):
1. On the desktop (the only machine that can reach PostgreSQL), run
       PYTHONPATH=src python -m tsa.data freeze
   This calls `load_from_database` for both series, validates the result and
   writes data/snapshot/<series>.csv plus data/snapshot/manifest.json.
2. Commit and push the snapshot. Everyone else only ever reads the snapshot via
   `load_snapshot` / `load_aligned`, so the whole team uses identical data.

Data contract: one row per trading day, columns DATA_COLUMNS, prices > 0.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone

import pandas as pd

from . import config

DATA_COLUMNS = ["date", "open", "high", "low", "close"]


# -----------------------------------------------------------------------------
# 1. Database loader  --  TODO (data owner): fill in on the desktop
# -----------------------------------------------------------------------------
def load_from_database(series: str) -> pd.DataFrame:
    """Return daily OHLC data for `series` ("sp500" or "vix") from PostgreSQL.

    TODO(data owner):
      * Connect using the PG* variables in .env (see .env.example).
        libpq-based drivers such as psycopg read PGHOST/PGUSER/... automatically.
      * Query the table that holds `series`.
      * Return a DataFrame with exactly DATA_COLUMNS
        (date as a date/datetime, prices as floats), one row per trading day.
      * Do not filter the sample window here; `load_aligned` does that.
    """
    raise NotImplementedError(
        "Database loader not written yet. Fill in tsa.data.load_from_database "
        "on the desktop, then run: PYTHONPATH=src python -m tsa.data freeze"
    )


# -----------------------------------------------------------------------------
# 2. Validation
# -----------------------------------------------------------------------------
def validate(df: pd.DataFrame, series: str) -> pd.DataFrame:
    """Check the data contract and return a clean copy indexed by date.

    Raises ValueError with a readable message instead of failing silently.
    """
    missing = [c for c in DATA_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{series}: missing columns {missing}")

    out = df[DATA_COLUMNS].copy()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    out = out.sort_values("date")

    problems = []
    if out["date"].duplicated().any():
        problems.append(f"{out['date'].duplicated().sum()} duplicate dates")
    if out["close"].isna().any():
        problems.append(f"{out['close'].isna().sum()} missing closes")
    prices = out[["open", "high", "low", "close"]]
    if (prices <= 0).any().any():
        problems.append("non-positive prices (logs would fail)")
    if (out["high"] < out["low"]).any():
        problems.append(f"{(out['high'] < out['low']).sum()} rows with high < low")
    if problems:
        raise ValueError(f"{series}: " + "; ".join(problems))

    return out.set_index("date")


# -----------------------------------------------------------------------------
# 3. Frozen snapshot (what everyone actually uses)
# -----------------------------------------------------------------------------
def snapshot_path(series: str):
    return config.SNAPSHOT_DIR / f"{series}.csv"


def freeze_snapshot(series: str, df: pd.DataFrame) -> dict:
    """Validate and write data/snapshot/<series>.csv. Returns manifest info."""
    clean = validate(df, series)
    config.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    path = snapshot_path(series)
    clean.to_csv(path, date_format="%Y-%m-%d")
    return {
        "file": path.name,
        "rows": int(len(clean)),
        "first_date": clean.index.min().strftime("%Y-%m-%d"),
        "last_date": clean.index.max().strftime("%Y-%m-%d"),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def load_snapshot(series: str) -> pd.DataFrame:
    """Read data/snapshot/<series>.csv as a validated, date-indexed DataFrame."""
    path = snapshot_path(series)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. The snapshot is created on the desktop with "
            "`PYTHONPATH=src python -m tsa.data freeze`, then committed; run `git pull`."
        )
    return validate(pd.read_csv(path), series)


def load_aligned(start: str = config.START_DATE, end: str = config.END_DATE) -> dict[str, pd.DataFrame]:
    """Load both snapshots, keep only dates present in BOTH, restrict to [start, end].

    README 4.4: both series must use exactly the same trading days, so the
    hold-out period is identical for the S&P 500 and the VIX.
    """
    frames = {s: load_snapshot(s) for s in config.SERIES}
    common = frames["sp500"].index.intersection(frames["vix"].index)
    common = common[(common >= pd.Timestamp(start)) & (common <= pd.Timestamp(end))]
    dropped = {s: len(f.loc[start:end]) - len(common) for s, f in frames.items()}
    if any(dropped.values()):
        print(f"[load_aligned] dates dropped to align the two series: {dropped}")
    return {s: f.loc[common] for s, f in frames.items()}


# -----------------------------------------------------------------------------
# 4. Train / hold-out split
# -----------------------------------------------------------------------------
def split_holdout(y: pd.Series, h: int = config.HOLDOUT) -> tuple[pd.Series, pd.Series]:
    """Guideline: remove the last `h` values for the final forecast comparison."""
    if len(y) <= h:
        raise ValueError(f"series has {len(y)} values; cannot hold out {h}")
    return y.iloc[:-h], y.iloc[-h:]


# -----------------------------------------------------------------------------
# CLI:  PYTHONPATH=src python -m tsa.data freeze
# -----------------------------------------------------------------------------
def _freeze_all() -> None:
    manifest = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "PostgreSQL on the desktop (see tsa.data.load_from_database)",
        "series": {},
    }
    for s in config.SERIES:
        manifest["series"][s] = freeze_snapshot(s, load_from_database(s))
        print(f"froze {s}: {manifest['series'][s]}")
    (config.SNAPSHOT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Done. Now: git add data/snapshot && git commit -m 'Freeze data snapshot' && git push")


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        _freeze_all()
    else:
        print("usage: PYTHONPATH=src python -m tsa.data freeze")
