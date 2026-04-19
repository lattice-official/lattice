"""Data injection service — EOD and live data point ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd

from lattice_engine.cache.store import CacheStore
from lattice_engine.cache.watermark import WatermarkStore
from lattice_engine.core.builtin_vintage_provider import BuiltinVintageProvider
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
    knowledge_date: date | None = None


@dataclass
class BatchValidationError(Exception):
    """Raised when one or more points in a batch fail validation."""

    errors: list[dict[str, Any]]

    def __str__(self) -> str:
        return f"Batch validation failed: {len(self.errors)} error(s)"


class DataInjectionService:
    """Handles EOD and live data injection into the Lattice cache/live store.

    Step 16: an EOD inject now carries an optional ``knowledge_date`` which
    drives vintage tracking. When ``kd > obs_date`` the inject is treated
    as a revision/late-publication — it appends to ``source_revision_log``,
    advances the source watermark, and will trigger lazy staleness refresh
    of downstream calcs on their next read.

    For sources backed by :class:`BuiltinVintageProvider`, every inject
    also writes to ``core_data_vintage`` so the vintage store remains
    authoritative.
    """

    def __init__(
        self,
        cache: CacheStore,
        live_store: LiveDataStore,
        core_registry: CoreDataRegistry,
        watermark_store: WatermarkStore | None = None,
    ) -> None:
        self._cache = cache
        self._live_store = live_store
        self._core_registry = core_registry
        self._watermarks = watermark_store

    # ------------------------------------------------------------------
    # Single-point injection
    # ------------------------------------------------------------------

    async def inject_eod(
        self,
        source: str,
        dt: date,
        value: float,
        knowledge_date: date | None = None,
    ) -> None:
        """Inject a permanent EOD data point.

        Args:
            source: Qualified source, e.g. ``'econ:CPI'``.
            dt: Observation date.
            value: Numeric value.
            knowledge_date: When this value became known. Defaults to
                ``date.today()`` when omitted. A value with ``kd > dt``
                (revision or late publication) advances the source's
                revision watermark and triggers downstream staleness
                detection on next read.
        """
        self._validate_source(source)
        kd = knowledge_date if knowledge_date is not None else date.today()
        provider, _ = self._core_registry.resolve(source)

        # If this source is backed by BuiltinVintageProvider, persist the
        # full (obs, kd, value) tuple so the vintage store is authoritative.
        if isinstance(provider, BuiltinVintageProvider):
            await self._cache.write_core_vintage(source, dt, kd, value)
            # Only overwrite the latest-view row when this vintage is the
            # newest known for the obs (protects against out-of-order
            # injection of older vintages).
            latest_kd = await self._cache.get_max_known_kd(source, dt)
            if kd >= (latest_kd or kd):
                await self._write_latest_view(source, dt, value, kd)
        else:
            await self._write_latest_view(source, dt, value, kd)

        # Watermark + revision-log update (no-op when kd == obs).
        if self._watermarks is not None:
            await self._watermarks.record_vintage_event(source, dt, kd)

        # EOD cutover: discard any live data for this source+date.
        self._live_store.clear_for_source(source, dt)

    async def inject_live(self, source: str, dt: date, value: float) -> None:
        """Inject a transient live data point into the in-memory store."""
        self._validate_source(source)
        self._live_store.set(source, dt, value)

    # ------------------------------------------------------------------
    # Batch injection (all-or-nothing)
    # ------------------------------------------------------------------

    async def inject_batch(self, points: list[InjectionPoint]) -> int:
        """Inject multiple data points atomically.

        Validates all points upfront. If any fail, raises
        ``BatchValidationError`` with per-point error details and writes
        nothing. Returns the number of points written on success.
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

        # Phase 2: EOD vs live. EOD points are written one-by-one via
        # inject_eod() to preserve vintage-store semantics. Batch write
        # for non-vintage providers is still possible but the overhead
        # vs correctness trade-off favors individual calls here.
        eod_points = [p for p in points if p.type == "eod"]
        live_points = [p for p in points if p.type == "live"]

        for pt in eod_points:
            await self.inject_eod(
                pt.source, pt.date, pt.value, pt.knowledge_date,
            )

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
            cached_sources = set(await self._cache.list_core_series())
            live_sources = set(self._live_store.get_all_sources())
            sources = sorted(cached_sources | live_sources)

        result: list[dict[str, Any]] = []
        for src in sources:
            entry: dict[str, Any] = {"name": src}

            latest = await self._cache.get_latest_for_source(src)
            if latest is not None:
                entry["last_eod_date"] = latest[0].isoformat()
                entry["last_eod_value"] = latest[1]
            else:
                entry["last_eod_date"] = None
                entry["last_eod_value"] = None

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

    async def _write_latest_view(
        self, source: str, dt: date, value: float, kd: date,
    ) -> None:
        """Write latest-view row to ``calc_data`` and companion
        ``calc_data_vintage`` row so downstream calcs can read per-obs kd.
        """
        series_id = await self._cache.get_or_create_series(
            calc_name=source, params_hash="", params={}, calc_pack="__core__",
        )
        series = pd.Series(
            [value], index=pd.DatetimeIndex([pd.Timestamp(dt)])
        )
        await self._cache.write(series_id, series)
        await self._cache.write_vintage_entries(series_id, [{
            "date": dt,
            "source": source,
            "knowledge_date": kd,
            "min_obs": dt,
            "max_obs": dt,
        }])

    def _validate_source(self, source: str) -> None:
        """Ensure source matches a registered core data prefix."""
        try:
            self._core_registry.resolve(source)
        except UnknownProviderError as exc:
            raise InvalidSourceError(str(exc)) from exc
