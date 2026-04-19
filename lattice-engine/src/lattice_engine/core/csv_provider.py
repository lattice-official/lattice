"""CSV-based core data provider for development and testing."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from lattice_engine.core.errors import (
    ConfigurationError,
    DataNotFoundError,
    VintageNotSupportedError,
)
from lattice_engine.core.provider import CoreDataProvider, FetchResult


class CSVDataProvider(CoreDataProvider):
    """Serves core data from CSV files.

    Each identifier maps to a CSV file named ``<identifier>.csv`` in
    *data_dir*.  Files must have columns ``date`` and ``value``.

    CSV files are treated as append-only: every row's ``knowledge_date`` is
    taken to equal its ``observation_date``. Corrections must go through
    :class:`DataInjectionService` with an explicit ``knowledge_date`` — the
    CSV reader does not attempt to detect file edits.
    """

    def __init__(self, prefix: str, data_dir: Path | str) -> None:
        self._prefix = prefix
        self._data_dir = Path(data_dir)

    @property
    def prefix(self) -> str:
        return self._prefix

    def supports_vintage(self) -> bool:
        return False

    async def fetch(
        self,
        identifier: str,
        start_date: date,
        end_date: date,
        as_of: date | None = None,
    ) -> FetchResult:
        if as_of is not None:
            raise VintageNotSupportedError(
                f"CSV provider '{self._prefix}' does not support as_of queries. "
                f"Use a vintage-aware provider (BuiltinVintageProvider) for "
                f"point-in-time data."
            )

        csv_path = self._data_dir / f"{identifier}.csv"
        if not csv_path.exists():
            raise DataNotFoundError(
                f"No data file for {self._prefix}:{identifier} "
                f"(expected {csv_path})"
            )

        df = pd.read_csv(csv_path, parse_dates=["date"], index_col="date")
        series = df["value"].sort_index()
        series.name = f"{self._prefix}:{identifier}"

        mask = (series.index.date >= start_date) & (series.index.date <= end_date)
        filtered = series[mask]

        # kd == obs for every row: append-only semantics. Unified watermark
        # rule treats these as non-revisions (never advances watermark).
        vintages = {idx.date(): idx.date() for idx in filtered.index}
        return FetchResult(data=filtered, vintages=vintages)

    async def list_identifiers(self) -> list[str]:
        if not self._data_dir.exists():
            return []
        return sorted(f.stem for f in self._data_dir.glob("*.csv"))

    async def validate(self) -> None:
        if not self._data_dir.exists():
            raise ConfigurationError(
                f"Data directory does not exist: {self._data_dir}"
            )
        if not list(self._data_dir.glob("*.csv")):
            raise ConfigurationError(
                f"No CSV files found in {self._data_dir}"
            )
