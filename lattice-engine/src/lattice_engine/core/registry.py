"""Core data provider registry — routes requests by prefix."""

from __future__ import annotations

from datetime import date

from lattice_engine.core.errors import UnknownProviderError, VintageNotSupportedError
from lattice_engine.core.provider import CoreDataProvider, FetchResult


class CoreDataRegistry:
    """Manages core data providers and routes fetch requests by prefix."""

    def __init__(self) -> None:
        self._providers: dict[str, CoreDataProvider] = {}
        self._frequencies: dict[str, str] = {}  # prefix -> "D"/"W"/"M"/"Q"/"A"

    def register(self, provider: CoreDataProvider, frequency: str = "D") -> None:
        """Register a provider.  Duplicate prefixes are rejected."""
        if provider.prefix in self._providers:
            raise ValueError(f"Duplicate provider prefix: {provider.prefix!r}")
        self._providers[provider.prefix] = provider
        self._frequencies[provider.prefix] = frequency

    def get_frequency(self, source: str) -> str:
        """Return the declared frequency for *source*'s provider.

        Falls back to ``"D"`` for unregistered sources (shouldn't happen in
        practice — :meth:`is_core_data` gates the call sites).
        """
        prefix = source.partition(":")[0]
        return self._frequencies.get(prefix, "D")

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
        self,
        source: str,
        start_date: date,
        end_date: date,
        as_of: date | None = None,
    ) -> FetchResult:
        """Fetch data for a fully-qualified source string.

        ``as_of`` is forwarded to the provider. If the provider doesn't
        support vintages, we surface the error early with the registry's
        prefix in the message (better diagnostics than letting the
        provider raise a generic one).
        """
        provider, identifier = self.resolve(source)
        if as_of is not None and not provider.supports_vintage():
            raise VintageNotSupportedError(
                f"Provider '{provider.prefix}' for source '{source}' does not "
                f"support as_of queries."
            )
        return await provider.fetch(identifier, start_date, end_date, as_of=as_of)

    def get_prefixes(self) -> list[str]:
        """Return all registered prefixes (for DAG resolver leaf detection)."""
        return sorted(self._providers)

    def is_core_data(self, source: str) -> bool:
        """Check whether *source* matches a registered provider prefix."""
        prefix = source.partition(":")[0]
        return prefix in self._providers

    def supports_vintage(self, source: str) -> bool:
        """Whether the provider for *source* supports vintage queries."""
        provider, _ = self.resolve(source)
        return provider.supports_vintage()

    async def validate_all(self) -> None:
        """Call ``validate()`` on every registered provider.

        Raises the first ``ConfigurationError`` encountered.
        """
        for provider in self._providers.values():
            await provider.validate()
