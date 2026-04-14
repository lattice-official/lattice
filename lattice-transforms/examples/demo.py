"""Lattice transforms demo with real SPX market data.

Run the download script first if you haven't already:
    python download_data.py

Then run this demo:
    python demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from lattice_sdk.testing import LocalTestRunner
from lattice_transforms.returns import log_returns, simple_returns
from lattice_transforms.stats import rolling_mean, rolling_std, zscore


def load_spx_data() -> pd.Series:
    csv_path = Path(__file__).parent / "data" / "spx_close.csv"
    if not csv_path.exists():
        print(f"Data file not found: {csv_path}")
        print("Run 'python download_data.py' first.")
        sys.exit(1)
    df = pd.read_csv(csv_path, index_col="date", parse_dates=True)
    series = df["close"]
    series.name = "spx_close"
    return series


def main() -> None:
    spx = load_spx_data()
    print(f"Loaded SPX data: {len(spx)} trading days")
    print(f"Date range: {spx.index[0].date()} to {spx.index[-1].date()}")
    print(f"Last close: {spx.iloc[-1]:.2f}\n")

    # Set up the test runner.
    runner = LocalTestRunner()
    runner.register_data("market_data:spx_close", spx)
    runner.register_calculation(rolling_mean)
    runner.register_calculation(rolling_std)
    runner.register_calculation(zscore)
    runner.register_calculation(simple_returns)
    runner.register_calculation(log_returns)

    common = {"source": "market_data:spx_close"}
    start, end = "2024-01-01", "2024-12-31"

    # 1. 20-day rolling mean
    result = runner.compute(
        rolling_mean,
        params={**common, "window": 20},
        start_date=start,
        end_date=end,
    )
    print("=" * 60)
    print("20-DAY ROLLING MEAN (2024)")
    print("=" * 60)
    print(result.tail(10).to_string())
    print(f"({len(result)} rows)\n")

    # 2. 20-day rolling std
    result = runner.compute(
        rolling_std,
        params={**common, "window": 20},
        start_date=start,
        end_date=end,
    )
    print("=" * 60)
    print("20-DAY ROLLING STD (2024)")
    print("=" * 60)
    print(result.tail(10).to_string())
    print(f"({len(result)} rows)\n")

    # 3. 20-day z-score
    result = runner.compute(
        zscore,
        params={**common, "window": 20},
        start_date=start,
        end_date=end,
    )
    print("=" * 60)
    print("20-DAY Z-SCORE (2024)")
    print("=" * 60)
    print(result.tail(10).to_string())
    print(f"({len(result)} rows)\n")

    # 4. Simple returns
    result = runner.compute(
        simple_returns,
        params=common,
        start_date=start,
        end_date=end,
    )
    print("=" * 60)
    print("SIMPLE RETURNS (2024)")
    print("=" * 60)
    print(result.tail(10).to_string())
    print(f"({len(result)} rows)\n")

    # 5. Log returns
    result = runner.compute(
        log_returns,
        params=common,
        start_date=start,
        end_date=end,
    )
    print("=" * 60)
    print("LOG RETURNS (2024)")
    print("=" * 60)
    print(result.tail(10).to_string())
    print(f"({len(result)} rows)\n")

    # 6. 60-day z-score (different window — demonstrates parameter reuse)
    result = runner.compute(
        zscore,
        params={**common, "window": 60},
        start_date=start,
        end_date=end,
    )
    print("=" * 60)
    print("60-DAY Z-SCORE (2024)")
    print("=" * 60)
    print(result.tail(10).to_string())
    print(f"({len(result)} rows)\n")

    print("Demo complete.")


if __name__ == "__main__":
    main()
