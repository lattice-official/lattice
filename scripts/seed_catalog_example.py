"""Example: seed the catalog with derived + raw entries via REST.

Mirrors the data shipped under ``./data`` (after running
``scripts/download_macro_data.py`` for the FRED bundle):

* ``./data/market_data/{aapl,msft,googl,amzn}_close.csv`` -> ``market_data:`` prefix
* ``./data/macro/{cpi_headline,cpi_core,unemployment,fed_funds}.csv`` -> ``macro:`` prefix

Operators run this once against a freshly migrated engine to populate the
catalog. There is no YAML-driven bootstrap — the catalog table is mutable
state, owned by REST. When the SDK CLI lands in Step 17 the equivalent
will be ``lattice catalog create --from-file ...``.

Usage:
    LATTICE_API_URL=http://localhost:8000 \\
        uv run python scripts/seed_catalog_example.py
"""

from __future__ import annotations

import os
import sys
from typing import Any

import httpx


API_URL = os.environ.get("LATTICE_API_URL", "http://localhost:8000")


# ---------------------------------------------------------------------------
# Raw entries — one per CSV under ./data
# ---------------------------------------------------------------------------

EQUITY_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN"]


def _equity_raw(ticker: str) -> dict[str, Any]:
    return {
        "symbol":      f"US.EQUITY.{ticker}.CLOSE",
        "kind":        "raw",
        "source":      f"market_data:{ticker.lower()}_close",
        "country":     "US",
        # Concept tagged per ticker so multiple raw equity closes can coexist
        # without colliding on the (country, concept, frequency) canonical
        # partial-unique index.
        "concept":     f"EQUITY_CLOSE_{ticker}",
        "frequency":   "D",
        "unit":        "usd",
        "canonical":   True,
        "tags":        {"ticker": ticker, "publisher": "yfinance"},
        "description": f"{ticker} daily close (USD)",
    }


MACRO_RAW = [
    {
        "symbol":      "US.CPI.HEADLINE",
        "kind":        "raw",
        "source":      "macro:cpi_headline",
        "country":     "US",
        "concept":     "CPI",
        "frequency":   "M",
        "unit":        "index_1982_84",
        "canonical":   True,
        "tags":        {"publisher": "BLS", "adjustment": "SA", "fred_id": "CPIAUCSL"},
        "description": "CPI All Urban Consumers, SA, 1982-84=100",
    },
    {
        "symbol":      "US.CPI.CORE",
        "kind":        "raw",
        "source":      "macro:cpi_core",
        "country":     "US",
        "concept":     "CPI_CORE",
        "frequency":   "M",
        "unit":        "index_1982_84",
        "canonical":   True,
        "tags":        {"publisher": "BLS", "adjustment": "SA", "fred_id": "CPILFESL"},
        "description": "Core CPI (less food + energy), SA",
    },
    {
        "symbol":      "US.UNEMPLOYMENT",
        "kind":        "raw",
        "source":      "macro:unemployment",
        "country":     "US",
        "concept":     "UNEMPLOYMENT",
        "frequency":   "M",
        "unit":        "pct",
        "canonical":   True,
        "tags":        {"publisher": "BLS", "adjustment": "SA", "fred_id": "UNRATE"},
        "description": "US unemployment rate (U-3), SA",
    },
    {
        "symbol":      "US.RATE.FED_FUNDS",
        "kind":        "raw",
        "source":      "macro:fed_funds",
        "country":     "US",
        "concept":     "FED_FUNDS",
        "frequency":   "M",
        "unit":        "pct",
        "canonical":   True,
        "tags":        {"publisher": "FRB", "fred_id": "FEDFUNDS"},
        "description": "Effective Federal Funds Rate, monthly average",
    },
]


# ---------------------------------------------------------------------------
# Derived entries — batch-enabled, exercise rolling stats / zscore / returns
# ---------------------------------------------------------------------------

DERIVED = [
    # AAPL — 20d rolling mean, anchored 5y back so first batch builds full history
    {
        "symbol":      "US.EQUITY.AAPL.CLOSE.MEAN20",
        "kind":        "derived",
        "calc":        "rolling_mean",
        "params":      {"source": "market_data:aapl_close", "window": 20},
        "country":     "US",
        "concept":     "EQUITY_MEAN20_AAPL",
        "frequency":   "D",
        "unit":        "usd",
        "canonical":   True,
        "tags":        {"ticker": "AAPL", "transform": "rolling_mean", "window": "20"},
        "batch_enabled":       True,
        "batch_history_depth": 1825,    # ~5 years
        "batch_schedule_cron": "0 6 * * 1-5",
        "description": "AAPL 20-day rolling mean close, refreshed weekday 6AM ET",
    },
    # AAPL — 60d zscore
    {
        "symbol":      "US.EQUITY.AAPL.CLOSE.ZSCORE60",
        "kind":        "derived",
        "calc":        "zscore",
        "params":      {"source": "market_data:aapl_close", "window": 60},
        "country":     "US",
        "concept":     "EQUITY_ZSCORE60_AAPL",
        "frequency":   "D",
        "unit":        "stddev",
        "canonical":   True,
        "tags":        {"ticker": "AAPL", "transform": "zscore", "window": "60"},
        "batch_enabled":       True,
        "batch_history_depth": 1825,
        "batch_schedule_cron": "0 6 * * 1-5",
        "description": "AAPL 60-day rolling z-score, refreshed weekday 6AM ET",
    },
    # AAPL — daily simple returns
    {
        "symbol":      "US.EQUITY.AAPL.RETURNS",
        "kind":        "derived",
        "calc":        "simple_returns",
        "params":      {"source": "market_data:aapl_close"},
        "country":     "US",
        "concept":     "EQUITY_RETURNS_AAPL",
        "frequency":   "D",
        "unit":        "pct",
        "canonical":   True,
        "tags":        {"ticker": "AAPL", "transform": "simple_returns"},
        "batch_enabled":       True,
        "batch_history_depth": 1825,
        "batch_schedule_cron": "0 6 * * 1-5",
        "description": "AAPL daily simple returns",
    },
    # CPI headline — 12-month rolling mean, anchored to series start
    {
        "symbol":      "US.CPI.HEADLINE.MEAN12M",
        "kind":        "derived",
        "calc":        "rolling_mean",
        "params":      {"source": "macro:cpi_headline", "window": 12},
        "country":     "US",
        "concept":     "CPI_MA12",
        "frequency":   "M",
        "unit":        "index_1982_84",
        "canonical":   True,
        "tags":        {"transform": "rolling_mean", "window": "12"},
        "batch_enabled":       True,
        "batch_history_start": "1990-01-01",
        "batch_schedule_cron": "0 9 15 * *",
        "description": "12-month rolling mean of headline CPI, full history since 1990",
    },
]


ENTRIES: list[dict[str, Any]] = (
    [_equity_raw(t) for t in EQUITY_TICKERS]
    + MACRO_RAW
    + DERIVED
)


def main() -> int:
    print(f"Seeding {len(ENTRIES)} catalog entries against {API_URL}")
    with httpx.Client(base_url=API_URL, timeout=30.0) as client:
        for entry in ENTRIES:
            r = client.post("/catalog/entries", json=entry)
            if r.status_code == 201:
                print(f"  created  {entry['symbol']}")
            elif r.status_code == 409:
                print(f"  exists   {entry['symbol']}  (skipped)")
            else:
                print(
                    f"  FAILED   {entry['symbol']}  "
                    f"-> {r.status_code} {r.text}",
                    file=sys.stderr,
                )
                return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
