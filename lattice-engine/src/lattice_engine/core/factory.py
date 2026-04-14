"""Config-driven core data provider instantiation."""

from __future__ import annotations

from pathlib import Path

from lattice_engine.config import CoreDataProviderConfig
from lattice_engine.core.csv_provider import CSVDataProvider
from lattice_engine.core.errors import ConfigurationError
from lattice_engine.core.provider import CoreDataProvider
from lattice_engine.core.registry import CoreDataRegistry

PROVIDER_TYPES: dict[str, type[CoreDataProvider]] = {
    "csv": CSVDataProvider,
}


def create_registry(configs: list[CoreDataProviderConfig]) -> CoreDataRegistry:
    """Instantiate providers from configuration and return a populated registry.

    Raises:
        ConfigurationError: If a provider type is unknown.
    """
    registry = CoreDataRegistry()
    for cfg in configs:
        provider_cls = PROVIDER_TYPES.get(cfg.type)
        if provider_cls is None:
            raise ConfigurationError(
                f"Unknown provider type {cfg.type!r}. "
                f"Available types: {sorted(PROVIDER_TYPES)}"
            )
        provider = provider_cls(prefix=cfg.prefix, **cfg.params)
        registry.register(provider)
    return registry
