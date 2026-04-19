"""Exceptions for core data providers."""

from __future__ import annotations


class DataNotFoundError(Exception):
    """Raised when a provider does not recognize the requested identifier."""


class DataFetchError(Exception):
    """Raised when a provider cannot retrieve data from its upstream source."""


class UnknownProviderError(Exception):
    """Raised when no provider is registered for the given prefix."""


class ConfigurationError(Exception):
    """Raised when a provider's configuration is invalid (caught at startup)."""


class InvalidSourceError(Exception):
    """Raised when an injection targets an unknown data source prefix."""


class VintageNotSupportedError(Exception):
    """Raised when an ``as_of`` query targets a provider without vintage support.

    Also surfaced when a non-vintage provider would be needed as part of an
    ``as_of``-scoped DAG execution — the engine rejects rather than silently
    returning current-best data, which would defeat reproducibility.
    """
