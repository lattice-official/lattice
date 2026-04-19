"""Download macro / econ CSVs from FRED for local dev.

Pulls a small bundle of monthly series and writes them to ``data/macro/``
in the ``date,value`` schema the Lattice CSV provider expects. Idempotent:
re-running overwrites with the freshest publication.

Usage:
    uv run python scripts/download_macro_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pandas as pd


OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "macro"
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

# (filename_stem, FRED series id, description)
SERIES: list[tuple[str, str, str]] = [
    ("cpi_headline",  "CPIAUCSL", "CPI All Urban Consumers, SA, 1982-84=100"),
    ("cpi_core",      "CPILFESL", "Core CPI (less food + energy), SA"),
    ("unemployment",  "UNRATE",   "US unemployment rate (U-3), SA, %"),
    ("fed_funds",     "FEDFUNDS", "Effective Federal Funds Rate, monthly avg"),
]


def download_one(stem: str, series_id: str, description: str) -> int:
    url = FRED_CSV.format(series_id=series_id)
    r = httpx.get(url, timeout=30.0, follow_redirects=True)
    r.raise_for_status()
    out_raw = OUT_DIR / f"{stem}.raw.csv"
    out_raw.write_bytes(r.content)
    df = pd.read_csv(out_raw)
    if df.shape[1] != 2:
        raise ValueError(f"{series_id}: unexpected column count {df.shape[1]}")
    df.columns = ["date", "value"]
    df = df.dropna(subset=["value"])
    target = OUT_DIR / f"{stem}.csv"
    df.to_csv(target, index=False)
    out_raw.unlink()
    print(
        f"  {stem:14s} <- {series_id:10s}  rows={len(df):5d}  "
        f"{df['date'].min()} -> {df['date'].max()}  ({description})"
    )
    return len(df)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading FRED series to {OUT_DIR}")
    total = 0
    for stem, sid, desc in SERIES:
        try:
            total += download_one(stem, sid, desc)
        except Exception as exc:
            print(f"  FAILED {stem} <- {sid}: {exc}", file=sys.stderr)
            return 1
    print(f"Done. {total} total rows across {len(SERIES)} series.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
