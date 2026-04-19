#!/usr/bin/env python3
"""Download equity close prices from Yahoo Finance for development and testing.

Fetches daily close prices for a set of tickers and writes them as CSV files
that the Lattice CSV data provider can consume.

Usage:
    uv run python scripts/download_market_data.py
"""

from __future__ import annotations

from pathlib import Path

import yfinance as yf

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "market_data"

TICKERS: dict[str, str] = {
    "AAPL": "aapl_close",
    "MSFT": "msft_close",
    "GOOGL": "googl_close",
    "AMZN": "amzn_close",
}

START_DATE = "2020-01-01"
END_DATE = "2025-12-31"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for symbol, name in TICKERS.items():
        print(f"Downloading {symbol}...")
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=START_DATE, end=END_DATE)

        if df.empty:
            print(f"  ERROR: No data returned for {symbol}. Check your network connection.")
            raise SystemExit(1)

        series = df["Close"]
        # Strip timezone to avoid tz-aware vs tz-naive issues.
        series.index = series.index.tz_localize(None)

        csv_path = OUTPUT_DIR / f"{name}.csv"
        out = series.to_frame("value")
        out.index.name = "date"
        out.index = out.index.strftime("%Y-%m-%d")
        out.to_csv(csv_path)

        print(f"  {csv_path.name}: {len(series)} rows, [{series.min():.2f}, {series.max():.2f}]")

    print(f"\nDownloaded {len(TICKERS)} files to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
