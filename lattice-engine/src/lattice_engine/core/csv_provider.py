"""CSV-based core data provider for development and testing."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from lattice_engine.core.errors import ConfigurationError, DataNotFoundError
from lattice_engine.core.provider import CoreDataProvider


class CSVDataProvider(CoreDataProvider):
    """Serves core data from CSV files.

    Each identifier maps to a CSV file named ``<identifier>.csv`` in
    *data_dir*.  Files must have columns ``date`` and ``value``.
    """

    def __init__(self, prefix: str, data_dir: Path | str) -> None:
        self._prefix = prefix
        self._data_dir = Path(data_dir)

    @property
    def prefix(self) -> str:
        return self._prefix

    async def fetch(
        self, identifier: str, start_date: date, end_date: date
    ) -> pd.Series:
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
        return series[mask]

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
