"""Tests for DataInjectionService — integration tests with real DB."""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest
import pytest_asyncio

from lattice_engine.cache.store import CacheStore
from lattice_engine.core.errors import InvalidSourceError, UnknownProviderError
from lattice_engine.core.injection import (
    BatchValidationError,
    DataInjectionService,
    InjectionPoint,
)
from lattice_engine.core.live_store import LiveDataStore
from lattice_engine.core.registry import CoreDataRegistry


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_core_registry(*prefixes: str) -> CoreDataRegistry:
    """Build a CoreDataRegistry with mock providers for the given prefixes."""
    registry = CoreDataRegistry()
    for prefix in prefixes:
        provider = MagicMock()
        provider.prefix = prefix
        registry.register(provider)
    return registry


@pytest.fixture()
def live_store() -> LiveDataStore:
    return LiveDataStore(default_ttl=timedelta(hours=2))


@pytest.fixture()
def core_registry() -> CoreDataRegistry:
    return _make_core_registry("market_data")


@pytest_asyncio.fixture
async def service(cache_store, live_store, core_registry):
    return DataInjectionService(cache_store, live_store, core_registry)


# ---------------------------------------------------------------------------
# EOD injection
# ---------------------------------------------------------------------------


class TestInjectEOD:
    @pytest.mark.asyncio
    async def test_writes_to_cache(self, service, cache_store) -> None:
        await service.inject_eod("market_data:usd_10y", date(2026, 4, 1), 4.25)

        # Verify data is in cache
        series_id = await cache_store.get_or_create_series(
            calc_name="market_data:usd_10y",
            params_hash="",
            params={},
            calc_pack="__core__",
        )
        data = await cache_store.read(series_id, date(2026, 4, 1), date(2026, 4, 1))
        assert data is not None
        assert len(data) == 1
        assert float(data.iloc[0]) == 4.25

    @pytest.mark.asyncio
    async def test_upserts_existing_date(self, service, cache_store) -> None:
        await service.inject_eod("market_data:usd_10y", date(2026, 4, 1), 4.25)
        await service.inject_eod("market_data:usd_10y", date(2026, 4, 1), 4.30)

        series_id = await cache_store.get_or_create_series(
            calc_name="market_data:usd_10y",
            params_hash="",
            params={},
            calc_pack="__core__",
        )
        data = await cache_store.read(series_id, date(2026, 4, 1), date(2026, 4, 1))
        assert float(data.iloc[0]) == 4.30

    @pytest.mark.asyncio
    async def test_clears_live_data(self, service, live_store) -> None:
        live_store.set("market_data:usd_10y", date(2026, 4, 1), 4.27)
        await service.inject_eod("market_data:usd_10y", date(2026, 4, 1), 4.25)
        assert live_store.get("market_data:usd_10y", date(2026, 4, 1)) is None

    @pytest.mark.asyncio
    async def test_unknown_source_raises(self, service) -> None:
        with pytest.raises(InvalidSourceError):
            await service.inject_eod("bad_prefix:foo", date(2026, 4, 1), 1.0)


# ---------------------------------------------------------------------------
# Live injection
# ---------------------------------------------------------------------------


class TestInjectLive:
    @pytest.mark.asyncio
    async def test_stores_in_memory(self, service, live_store) -> None:
        await service.inject_live("market_data:usd_10y", date(2026, 4, 1), 4.27)
        point = live_store.get("market_data:usd_10y", date(2026, 4, 1))
        assert point is not None
        assert point.value == 4.27

    @pytest.mark.asyncio
    async def test_unknown_source_raises(self, service) -> None:
        with pytest.raises(InvalidSourceError):
            await service.inject_live("bad_prefix:foo", date(2026, 4, 1), 1.0)


# ---------------------------------------------------------------------------
# Batch injection
# ---------------------------------------------------------------------------


class TestInjectBatch:
    @pytest.mark.asyncio
    async def test_all_succeed(self, service, cache_store, live_store) -> None:
        points = [
            InjectionPoint("market_data:a", date(2026, 4, 1), 1.0, "eod"),
            InjectionPoint("market_data:b", date(2026, 4, 1), 2.0, "eod"),
            InjectionPoint("market_data:c", date(2026, 4, 1), 3.0, "live"),
        ]
        count = await service.inject_batch(points)
        assert count == 3

        # Verify EOD in cache
        latest_a = await cache_store.get_latest_for_source("market_data:a")
        assert latest_a is not None
        assert latest_a[1] == 1.0

        # Verify live in memory
        assert live_store.get("market_data:c", date(2026, 4, 1)) is not None

    @pytest.mark.asyncio
    async def test_validation_failure_writes_nothing(
        self, service, cache_store, live_store
    ) -> None:
        points = [
            InjectionPoint("market_data:good", date(2026, 4, 1), 1.0, "eod"),
            InjectionPoint("bad_prefix:fail", date(2026, 4, 1), 2.0, "eod"),
        ]
        with pytest.raises(BatchValidationError) as exc_info:
            await service.inject_batch(points)

        assert len(exc_info.value.errors) == 1
        assert exc_info.value.errors[0]["index"] == 1

        # Nothing was written
        latest = await cache_store.get_latest_for_source("market_data:good")
        assert latest is None

    @pytest.mark.asyncio
    async def test_empty_batch_succeeds(self, service) -> None:
        # Empty list is caught by schema validation, but service handles it
        count = await service.inject_batch([])
        assert count == 0


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


class TestGetStatus:
    @pytest.mark.asyncio
    async def test_status_after_eod_injection(self, service) -> None:
        await service.inject_eod("market_data:usd_10y", date(2026, 4, 1), 4.25)
        status = await service.get_status("market_data:usd_10y")
        assert len(status["sources"]) == 1
        src = status["sources"][0]
        assert src["name"] == "market_data:usd_10y"
        assert src["last_eod_date"] == "2026-04-01"
        assert src["last_eod_value"] == 4.25
        assert src["live"] is None

    @pytest.mark.asyncio
    async def test_status_with_live_data(self, service) -> None:
        await service.inject_live("market_data:usd_10y", date(2026, 4, 2), 4.27)
        status = await service.get_status("market_data:usd_10y")
        src = status["sources"][0]
        assert src["live"] is not None
        assert src["live"]["value"] == 4.27
        assert src["live"]["stale"] is False

    @pytest.mark.asyncio
    async def test_status_all_sources(self, service) -> None:
        await service.inject_eod("market_data:a", date(2026, 4, 1), 1.0)
        await service.inject_eod("market_data:b", date(2026, 4, 1), 2.0)
        status = await service.get_status(None)
        names = [s["name"] for s in status["sources"]]
        assert "market_data:a" in names
        assert "market_data:b" in names

    @pytest.mark.asyncio
    async def test_status_unknown_source_empty(self, service) -> None:
        status = await service.get_status("market_data:nonexistent")
        assert len(status["sources"]) == 1
        src = status["sources"][0]
        assert src["last_eod_date"] is None
        assert src["live"] is None
