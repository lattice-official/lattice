"""Abstract base class for core data providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

import pandas as pd


class CoreDataProvider(ABC):
    """Interface for core data source providers.

    Providers run in the engine process (trusted code, no subprocess
    isolation).  Each provider handles a single namespace prefix
    (e.g. ``"market_data"``).
    """

    @property
    @abstractmethod
    def prefix(self) -> str:
        """Namespace prefix this provider handles (e.g. ``'market_data'``)."""
        ...

    @abstractmethod
    async def fetch(
        self, identifier: str, start_date: date, end_date: date
    ) -> pd.Series:
        """Fetch time series data for *identifier* over ``[start_date, end_date]``.

        Args:
            identifier: The part after the prefix (e.g. ``'aapl_close'``).
            start_date: Start of date range (inclusive).
            end_date: End of date range (inclusive).

        Returns:
            ``pd.Series`` with ``DatetimeIndex`` and ``float`` values.

        Raises:
            DataNotFoundError: If *identifier* is unknown to this provider.
            DataFetchError: If the upstream source is unavailable.
        """
        ...

    @abstractmethod
    async def list_identifiers(self) -> list[str]:
        """Return all available identifiers under this prefix."""
        ...

    @abstractmethod
    async def validate(self) -> None:
        """Verify the provider is operational.

        Called at engine startup to catch misconfigurations early.

        Raises:
            ConfigurationError: If the provider is misconfigured.
        """
        ...
