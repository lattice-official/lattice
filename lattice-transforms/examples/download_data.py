"""Download ~5 years of S&P 500 close prices from Yahoo Finance.

Usage:
    python download_data.py
"""

from __future__ import annotations

from pathlib import Path

import yfinance as yf


def main() -> None:
    data_dir = Path(__file__).parent / "data"
    data_dir.mkdir(exist_ok=True)
    out_path = data_dir / "spx_close.csv"

    print("Downloading ^GSPC (S&P 500) close prices from Yahoo Finance...")
    ticker = yf.Ticker("^GSPC")
    df = ticker.history(start="2020-01-01", end="2025-12-31")

    if df.empty:
        print("ERROR: No data returned. Check your network connection.")
        raise SystemExit(1)

    series = df["Close"]
    series.name = "close"
    series.index.name = "date"

    # Strip timezone to avoid tz-aware vs tz-naive issues in LocalTestRunner.
    series.index = series.index.tz_localize(None)

    series.to_csv(out_path)
    print(f"Saved {len(series)} trading days to {out_path}")
    print(f"Date range: {series.index[0].date()} to {series.index[-1].date()}")


if __name__ == "__main__":
    main()
