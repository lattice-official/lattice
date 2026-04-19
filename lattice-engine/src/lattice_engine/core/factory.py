"""Config-driven core data provider instantiation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lattice_engine.config import CoreDataProviderConfig
from lattice_engine.core.builtin_vintage_provider import BuiltinVintageProvider
from lattice_engine.core.csv_provider import CSVDataProvider
from lattice_engine.core.errors import ConfigurationError
from lattice_engine.core.registry import CoreDataRegistry

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


def create_registry(
    configs: list[CoreDataProviderConfig],
    session_factory: "async_sessionmaker[AsyncSession] | None" = None,
) -> CoreDataRegistry:
    """Instantiate providers from configuration and return a populated registry.

    *session_factory* is required when any provider has
    ``type: builtin_vintage`` — that provider needs DB access.

    Raises:
        ConfigurationError: If a provider type is unknown or if a
            DB-backed provider is requested without a ``session_factory``.
    """
    registry = CoreDataRegistry()
    for cfg in configs:
        if cfg.type == "csv":
            provider = CSVDataProvider(prefix=cfg.prefix, **cfg.params)
        elif cfg.type == "builtin_vintage":
            if session_factory is None:
                raise ConfigurationError(
                    f"Provider 'builtin_vintage' requires a session_factory; "
                    f"provider prefix={cfg.prefix!r} cannot be constructed."
                )
            provider = BuiltinVintageProvider(
                prefix=cfg.prefix,
                session_factory=session_factory,
                **cfg.params,
            )
        else:
            raise ConfigurationError(
                f"Unknown provider type {cfg.type!r}. "
                f"Available types: ['builtin_vintage', 'csv']"
            )
        registry.register(provider, frequency=cfg.frequency or "D")
    return registry
