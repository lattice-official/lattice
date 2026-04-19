"""Abstract base class for core data providers.

Step 16 extends the contract with vintage (``knowledge_date``) support.
All providers now return :class:`FetchResult` which wraps the data plus
optional per-observation vintage metadata. Providers that don't model
vintages (pure append-only sources like market-data CSV) return
``vintages={obs: obs}`` so the unified watermark rule (``kd > obs`` advances
watermark; ``kd == obs`` is a no-op) applies uniformly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from lattice_engine.releases.service import ReleaseSlot


@dataclass
class FetchResult:
    """Return value for :meth:`CoreDataProvider.fetch`.

    Attributes:
        data: The time series (``DatetimeIndex``, ``float`` values).
        vintages: Per-observation ``knowledge_date``. For vintage-aware
            providers (Snowflake, BuiltinVintage) this is the real
            knowledge_date per observation. For append-only providers
            (CSV market data) this is ``{obs: obs}`` for every row.
            ``None`` is reserved for legacy paths that cannot supply any
            vintage info — such rows are never considered stale.
    """

    data: pd.Series
    vintages: dict[date, date] | None = None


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
        self,
        identifier: str,
        start_date: date,
        end_date: date,
        as_of: date | None = None,
    ) -> FetchResult:
        """Fetch time series data for *identifier* over ``[start_date, end_date]``.

        Args:
            identifier: The part after the prefix (e.g. ``'aapl_close'``).
            start_date: Start of date range (inclusive).
            end_date: End of date range (inclusive).
            as_of: If set, return only data with ``knowledge_date <= as_of``
                (point-in-time filter). Providers where ``supports_vintage()``
                returns ``False`` must raise :class:`VintageNotSupportedError`
                when ``as_of`` is not ``None``.

        Returns:
            :class:`FetchResult` wrapping the data and optional vintage map.

        Raises:
            DataNotFoundError: If *identifier* is unknown to this provider.
            DataFetchError: If the upstream source is unavailable.
            VintageNotSupportedError: If ``as_of`` is set but this provider
                does not support point-in-time queries.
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

    def supports_vintage(self) -> bool:
        """Whether this provider can serve point-in-time (``as_of``) data.

        Default ``False`` — only providers that can actually filter by
        ``knowledge_date`` (Snowflake, BuiltinVintageProvider) override this.
        """
        return False

    async def release_schedule(
        self,
        identifier: str,
        start_date: date,
        end_date: date,
    ) -> list["ReleaseSlot"] | None:
        """Return expected release slots for *identifier* in ``[start_date, end_date]``.

        Providers with first-party knowledge of publication timing
        (internal release tracker, vendor API that exposes a calendar)
        implement this method.  Providers that don't know their release
        schedule return ``None`` — the engine then falls back to the
        config-derived cadence in ``core_data.providers[].release_rule``.

        Default returns ``None`` (no provider-side schedule).  The engine
        treats this as "use the config cadence".
        """
        return None
