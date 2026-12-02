"""Read desktop PostgreSQL data and share validated daily OHLC snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config

DATA_COLUMNS = ["date", "open", "high", "low", "close"]
DATABASE_SERIES = {
    "sp500": ("SNP", "^GSPC", "yahoo_sp500_daily"),
    "vix": ("CBOE", "VIX", "cboe_vix_daily"),
}


# -----------------------------------------------------------------------------
# 1. Database loader (see AGENTS.md)
# -----------------------------------------------------------------------------
def load_from_database(series: str) -> pd.DataFrame:
    """Read all available sessions for the configured active index and feed."""
    if series not in DATABASE_SERIES:
        raise ValueError(f"Unknown database series {series!r}. Choose from {tuple(DATABASE_SERIES)}.")

    try:
        import psycopg
        from dotenv import dotenv_values
    except ImportError as exc:
        raise RuntimeError(
            'Install the desktop dependencies with '
            'python -m pip install "psycopg[binary]>=3.1" "python-dotenv>=1"'
        ) from exc

    settings = dotenv_values(config.REPO_ROOT / ".env", interpolate=False)
    # Explicit process PG* variables override the repo's connection defaults.
    connection = {
        arg: settings[env] for arg, env in {
            "host": "PGHOST", "port": "PGPORT", "dbname": "PGDATABASE",
            "user": "PGUSER", "password": "PGPASSWORD",
        }.items() if env not in os.environ and settings.get(env)
    }
    with psycopg.connect(connect_timeout=5, **connection) as conn:
        conn.read_only = True
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT b.session_date, b.open_price, b.high_price, b.low_price, b.close_price
                FROM market.daily_bars AS b
                JOIN market.instruments AS i USING (instrument_id)
                WHERE i.venue = %s AND i.symbol = %s AND b.source_code = %s
                  AND i.instrument_type = 'index' AND i.delisted_on IS NULL
                ORDER BY b.session_date
            """, DATABASE_SERIES[series])
            raw = pd.DataFrame(cursor.fetchall(), columns=DATA_COLUMNS)
    return validate(raw, series).reset_index()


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
    if df.empty:
        raise ValueError(f"{series}: no daily OHLC rows")

    out = df[DATA_COLUMNS].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    out = out.sort_values("date")

    problems = []
    if out["date"].isna().any():
        problems.append(f"{out['date'].isna().sum()} missing or invalid session dates")
    if out["date"].duplicated().any():
        problems.append(f"{out['date'].duplicated().sum()} duplicate dates")
    if out["close"].isna().any():
        problems.append(f"{out['close'].isna().sum()} missing closes")
    price_columns = DATA_COLUMNS[1:]
    prices = out[price_columns].apply(pd.to_numeric, errors="coerce").astype(float)
    out[price_columns] = prices
    if not np.isfinite(prices.to_numpy()).all():
        problems.append("missing, invalid or non-finite OHLC prices")
    if (prices <= 0).any().any():
        problems.append("non-positive prices (logs would fail)")
    if (out["high"] < out["low"]).any():
        problems.append(f"{(out['high'] < out['low']).sum()} rows with high < low")
    if any((out[c] < out["low"]).any() or (out[c] > out["high"]).any() for c in ("open", "close")):
        problems.append("open or close outside the daily range")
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
    staged = path.with_suffix(".csv.tmp")
    clean.to_csv(staged, date_format="%Y-%m-%d", lineterminator="\n")
    staged.replace(path)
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
        if series not in DATABASE_SERIES:
            raise FileNotFoundError(f"{path} not found. Retrieve the supplemental snapshot from the repository.")
        raise FileNotFoundError(
            f"{path} not found. The snapshot is created on the desktop with "
            f"`PYTHONPATH=src python -m tsa.data freeze {series}` or pulled from the repository."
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
def _freeze_series(series: list[str]) -> None:
    frames = {name: load_from_database(name) for name in series}
    config.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    lock = config.SNAPSHOT_DIR / ".freeze.lock"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(f"Snapshot freeze is locked by {lock}") from exc
    try:
        _write_database_snapshots(frames)
    finally:
        lock.rmdir()


def _write_database_snapshots(frames: dict[str, pd.DataFrame]) -> None:
    path = config.SNAPSHOT_DIR / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"series": {}}
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for name, frame in frames.items():
        venue, symbol, source_code = DATABASE_SERIES[name]
        record = freeze_snapshot(name, frame)
        record.update({
            "created_utc": created, "table": "market.daily_bars",
            "venue": venue, "symbol": symbol, "source_code": source_code,
        })
        manifest["series"][name] = record
        print(f"Froze {name}: {record['rows']} rows ({record['first_date']} to {record['last_date']})")
    staged = path.with_suffix(".json.tmp")
    staged.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    staged.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze"])
    parser.add_argument("series", nargs="*", metavar="SERIES", help="sp500 or vix (default: both)")
    args = parser.parse_args()
    invalid = set(args.series) - DATABASE_SERIES.keys()
    if invalid:
        parser.error(f"unknown series: {', '.join(sorted(invalid))}")
    _freeze_series(args.series or list(config.SERIES))
