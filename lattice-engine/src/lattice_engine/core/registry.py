"""Core data provider registry — routes requests by prefix."""

from __future__ import annotations

from datetime import date

import pandas as pd

from lattice_engine.core.errors import UnknownProviderError
from lattice_engine.core.provider import CoreDataProvider


class CoreDataRegistry:
    """Manages core data providers and routes fetch requests by prefix."""

    def __init__(self) -> None:
        self._providers: dict[str, CoreDataProvider] = {}

    def register(self, provider: CoreDataProvider) -> None:
        """Register a provider.  Duplicate prefixes are rejected."""
        if provider.prefix in self._providers:
            raise ValueError(f"Duplicate provider prefix: {provider.prefix!r}")
        self._providers[provider.prefix] = provider

    def resolve(self, source: str) -> tuple[CoreDataProvider, str]:
        """Parse a source string and return ``(provider, identifier)``.

        Args:
            source: Qualified source such as ``'market_data:aapl_close'``.

        Raises:
            UnknownProviderError: If no provider is registered for the prefix.
        """
        prefix, sep, identifier = source.partition(":")
        if not sep or not identifier:
            raise UnknownProviderError(
                f"Invalid source string {source!r} — expected '<prefix>:<identifier>'"
            )
        if prefix not in self._providers:
            raise UnknownProviderError(f"No provider for prefix {prefix!r}")
        return self._providers[prefix], identifier

    async def fetch(
        self, source: str, start_date: date, end_date: date
    ) -> pd.Series:
        """Fetch data for a fully-qualified source string."""
        provider, identifier = self.resolve(source)
        return await provider.fetch(identifier, start_date, end_date)

    def get_prefixes(self) -> list[str]:
        """Return all registered prefixes (for DAG resolver leaf detection)."""
        return sorted(self._providers)

    def is_core_data(self, source: str) -> bool:
        """Check whether *source* matches a registered provider prefix."""
        prefix = source.partition(":")[0]
        return prefix in self._providers

    async def validate_all(self) -> None:
        """Call ``validate()`` on every registered provider.

        Raises the first ``ConfigurationError`` encountered.
        """
        for provider in self._providers.values():
            await provider.validate()
