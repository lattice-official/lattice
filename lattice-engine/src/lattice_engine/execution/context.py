"""Live execution context — bundles live-specific dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

from lattice_engine.core.live_store import LiveDataStore
from lattice_engine.core.staleness import StalenessManager


@dataclass
class LiveExecutionContext:
    """Dependencies needed by the live execution strategy.

    Bundled into a single object so the ``ExecutionEngine`` constructor
    stays clean — one optional parameter instead of three.
    """

    live_store: LiveDataStore
    staleness_manager: StalenessManager
    market_timezone: ZoneInfo

    def today(self) -> date:
        """Return today's date in the configured market timezone."""
        return datetime.now(self.market_timezone).date()
