"""Data injection service — EOD and live data point ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd

from lattice_engine.cache.store import CacheStore
from lattice_engine.core.errors import InvalidSourceError, UnknownProviderError
from lattice_engine.core.live_store import LiveDataStore
from lattice_engine.core.registry import CoreDataRegistry


@dataclass
class InjectionPoint:
    """Validated injection request ready for writing."""

    source: str
    date: date
    value: float
    type: str  # "eod" | "live"


@dataclass
class BatchValidationError(Exception):
    """Raised when one or more points in a batch fail validation."""

    errors: list[dict[str, Any]]

    def __str__(self) -> str:
        return f"Batch validation failed: {len(self.errors)} error(s)"


class DataInjectionService:
    """Handles EOD and live data injection into the Lattice cache/live store."""

    def __init__(
        self,
        cache: CacheStore,
        live_store: LiveDataStore,
        core_registry: CoreDataRegistry,
    ) -> None:
        self._cache = cache
        self._live_store = live_store
        self._core_registry = core_registry

    # ------------------------------------------------------------------
    # Single-point injection
    # ------------------------------------------------------------------

    async def inject_eod(self, source: str, dt: date, value: float) -> None:
        """Inject a permanent EOD data point into the cache."""
        self._validate_source(source)
        series_id = await self._cache.get_or_create_series(
            calc_name=source, params_hash="", params={}, calc_pack="__core__",
        )
        series = pd.Series(
            [value], index=pd.DatetimeIndex([pd.Timestamp(dt)])
        )
        await self._cache.write(series_id, series)
        # EOD cutover: discard any live data for this source+date
        self._live_store.clear_for_source(source, dt)

    async def inject_live(self, source: str, dt: date, value: float) -> None:
        """Inject a transient live data point into the in-memory store."""
        self._validate_source(source)
        self._live_store.set(source, dt, value)

    # ------------------------------------------------------------------
    # Batch injection (all-or-nothing)
    # ------------------------------------------------------------------

    async def inject_batch(
        self, points: list[InjectionPoint]
    ) -> int:
        """Inject multiple data points atomically.

        Validates all points upfront.  If any fail, raises
        ``BatchValidationError`` with per-point error details and writes
        nothing.  Returns the number of points written on success.
        """
        # Phase 1: validate all
        errors: list[dict[str, Any]] = []
        for i, pt in enumerate(points):
            try:
                self._validate_source(pt.source)
            except InvalidSourceError as exc:
                errors.append({"index": i, "source": pt.source, "message": str(exc)})
        if errors:
            raise BatchValidationError(errors=errors)

        # Phase 2: separate EOD vs live
        eod_points = [p for p in points if p.type == "eod"]
        live_points = [p for p in points if p.type == "live"]

        # Phase 3: write EOD in a single transaction
        if eod_points:
            items: list[tuple[int, pd.Series]] = []
            for pt in eod_points:
                series_id = await self._cache.get_or_create_series(
                    calc_name=pt.source,
                    params_hash="",
                    params={},
                    calc_pack="__core__",
                )
                series = pd.Series(
                    [pt.value],
                    index=pd.DatetimeIndex([pd.Timestamp(pt.date)]),
                )
                items.append((series_id, series))
            await self._cache.write_batch(items)

            # EOD cutover for all EOD points
            for pt in eod_points:
                self._live_store.clear_for_source(pt.source, pt.date)

        # Phase 4: write live points
        for pt in live_points:
            self._live_store.set(pt.source, pt.date, pt.value)

        return len(points)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    async def get_status(self, source: str | None = None) -> dict[str, Any]:
        """Return data source status: last EOD date and live injection info.

        If *source* is given, returns status for that source only.
        Otherwise returns status for all known core data sources.
        """
        if source is not None:
            sources = [source]
        else:
            # Combine sources known to cache and live store
            cached_sources = set(await self._cache.list_core_series())
            live_sources = set(self._live_store.get_all_sources())
            sources = sorted(cached_sources | live_sources)

        result: list[dict[str, Any]] = []
        for src in sources:
            entry: dict[str, Any] = {"name": src}

            # EOD info from cache
            latest = await self._cache.get_latest_for_source(src)
            if latest is not None:
                entry["last_eod_date"] = latest[0].isoformat()
                entry["last_eod_value"] = latest[1]
            else:
                entry["last_eod_date"] = None
                entry["last_eod_value"] = None

            # Live info from memory
            live_point = self._live_store.get_status(src)
            if live_point is not None:
                now = datetime.now(timezone.utc)
                age = now - live_point.injected_at
                entry["live"] = {
                    "date": live_point.date.isoformat(),
                    "value": live_point.value,
                    "injected_at": live_point.injected_at.isoformat(),
                    "age_seconds": round(age.total_seconds()),
                    "stale": age > self._live_store.default_ttl,
                }
            else:
                entry["live"] = None

            result.append(entry)

        return {"sources": result}

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _validate_source(self, source: str) -> None:
        """Ensure source matches a registered core data prefix."""
        try:
            self._core_registry.resolve(source)
        except UnknownProviderError as exc:
            raise InvalidSourceError(str(exc)) from exc
