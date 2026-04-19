"""Tests for vintage-aware injection (Step 16).

Covers:
- ``knowledge_date`` default (today).
- Routing to ``core_data_vintage`` for BuiltinVintageProvider sources.
- Watermark advance iff ``kd > obs``.
- Revision log append iff ``kd > obs``.
- Latest-view protection: out-of-order older vintage does NOT overwrite.
"""

from __future__ import annotations

import datetime as dt
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
from sqlalchemy import text

from lattice_engine.core.builtin_vintage_provider import BuiltinVintageProvider
from lattice_engine.core.injection import DataInjectionService
from lattice_engine.core.live_store import LiveDataStore
from lattice_engine.core.registry import CoreDataRegistry


@pytest.fixture()
def live_store() -> LiveDataStore:
    return LiveDataStore()


@pytest_asyncio.fixture
async def vintage_registry(session_factory) -> CoreDataRegistry:
    reg = CoreDataRegistry()
    reg.register(BuiltinVintageProvider(prefix="econ", session_factory=session_factory))
    return reg


@pytest_asyncio.fixture
async def csv_registry() -> CoreDataRegistry:
    reg = CoreDataRegistry()
    provider = MagicMock()
    provider.prefix = "market"
    provider.supports_vintage = MagicMock(return_value=False)
    reg.register(provider)
    return reg


@pytest_asyncio.fixture
async def vintage_service(cache_store, live_store, vintage_registry, watermark_store):
    return DataInjectionService(
        cache_store, live_store, vintage_registry, watermark_store
    )


@pytest_asyncio.fixture
async def csv_service(cache_store, live_store, csv_registry, watermark_store):
    return DataInjectionService(
        cache_store, live_store, csv_registry, watermark_store
    )


# ---------------------------------------------------------------------------
# knowledge_date defaulting
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_kd_defaults_to_today(csv_service, watermark_store):
    """Omitted knowledge_date -> today. If obs < today, watermark advances."""
    obs = dt.date.today() - dt.timedelta(days=7)
    await csv_service.inject_eod("market:spx", obs, 5400.0)
    # kd = today, obs = week ago, so kd > obs -> revision event recorded.
    assert watermark_store.get("market:spx") == dt.date.today()


@pytest.mark.asyncio
async def test_kd_equals_obs_is_routine_append(csv_service, watermark_store):
    """Routine same-day inject (kd==obs): no watermark, no log."""
    obs = dt.date.today()
    await csv_service.inject_eod("market:spx", obs, 5400.0, knowledge_date=obs)
    assert watermark_store.get("market:spx") is None


# ---------------------------------------------------------------------------
# Vintage store routing (BuiltinVintageProvider)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_builtin_vintage_writes_to_core_data_vintage(
    vintage_service, session_factory, watermark_store,
):
    obs = dt.date(2026, 3, 31)
    kd = dt.date(2026, 4, 15)
    await vintage_service.inject_eod("econ:CPI", obs, 310.5, knowledge_date=kd)

    async with session_factory() as session:
        row = (await session.execute(text("""
            SELECT value, knowledge_date FROM core_data_vintage
            WHERE source = 'econ:CPI' AND observation_date = :obs
        """), {"obs": obs})).fetchone()

    assert row is not None
    assert row[0] == 310.5
    assert row[1] == kd
    assert watermark_store.get("econ:CPI") == kd


@pytest.mark.asyncio
async def test_builtin_vintage_multiple_vintages_stored(
    vintage_service, session_factory,
):
    obs = dt.date(2026, 3, 31)
    await vintage_service.inject_eod(
        "econ:CPI", obs, 310.0, knowledge_date=dt.date(2026, 4, 15),
    )
    await vintage_service.inject_eod(
        "econ:CPI", obs, 310.8, knowledge_date=dt.date(2026, 4, 30),
    )
    async with session_factory() as session:
        rows = (await session.execute(text("""
            SELECT knowledge_date, value FROM core_data_vintage
            WHERE source = 'econ:CPI' ORDER BY knowledge_date
        """))).fetchall()
    assert len(rows) == 2
    assert rows[0] == (dt.date(2026, 4, 15), 310.0)
    assert rows[1] == (dt.date(2026, 4, 30), 310.8)


@pytest.mark.asyncio
async def test_latest_view_tracks_newest_vintage(vintage_service, cache_store):
    obs = dt.date(2026, 3, 31)
    await vintage_service.inject_eod(
        "econ:CPI", obs, 310.0, knowledge_date=dt.date(2026, 4, 15),
    )
    await vintage_service.inject_eod(
        "econ:CPI", obs, 310.8, knowledge_date=dt.date(2026, 4, 30),
    )

    # Latest view in calc_data should reflect the newest kd's value.
    series_id = await cache_store.get_or_create_series(
        calc_name="econ:CPI", params_hash="", params={}, calc_pack="__core__",
    )
    data = await cache_store.read(series_id, obs, obs)
    assert data is not None
    assert float(data.iloc[0]) == 310.8


@pytest.mark.asyncio
async def test_out_of_order_older_vintage_does_not_overwrite_latest_view(
    vintage_service, cache_store,
):
    """Injecting an older vintage after a newer one must not downgrade the
    latest-view value; the vintage table still records both.
    """
    obs = dt.date(2026, 3, 31)
    await vintage_service.inject_eod(
        "econ:CPI", obs, 310.8, knowledge_date=dt.date(2026, 4, 30),
    )
    # Now inject an older vintage (backfill / historical revision record)
    await vintage_service.inject_eod(
        "econ:CPI", obs, 310.0, knowledge_date=dt.date(2026, 4, 15),
    )

    series_id = await cache_store.get_or_create_series(
        calc_name="econ:CPI", params_hash="", params={}, calc_pack="__core__",
    )
    data = await cache_store.read(series_id, obs, obs)
    # Latest view still reflects newest vintage.
    assert float(data.iloc[0]) == 310.8


# ---------------------------------------------------------------------------
# Revision log append
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_revision_log_records_when_kd_gt_obs(vintage_service, session_factory):
    await vintage_service.inject_eod(
        "econ:CPI", dt.date(2026, 3, 31), 310.0,
        knowledge_date=dt.date(2026, 4, 15),
    )
    async with session_factory() as session:
        rows = (await session.execute(text("""
            SELECT source, obs_date, knowledge_date FROM source_revision_log
        """))).fetchall()
    assert len(rows) == 1
    assert rows[0] == ("econ:CPI", dt.date(2026, 3, 31), dt.date(2026, 4, 15))


@pytest.mark.asyncio
async def test_revision_log_silent_when_kd_equals_obs(
    vintage_service, session_factory,
):
    obs = dt.date(2026, 3, 31)
    await vintage_service.inject_eod("econ:CPI", obs, 310.0, knowledge_date=obs)
    async with session_factory() as session:
        count = (await session.execute(text(
            "SELECT COUNT(*) FROM source_revision_log"
        ))).scalar_one()
    assert count == 0


# ---------------------------------------------------------------------------
# CSV-path vintage entries on calc_data_vintage (for staleness)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_csv_inject_populates_calc_data_vintage_for_core(
    csv_service, cache_store,
):
    obs = dt.date(2026, 4, 10)
    kd = dt.date(2026, 4, 17)  # correction scenario
    await csv_service.inject_eod("market:spx", obs, 5432.0, knowledge_date=kd)

    series_id = await cache_store.get_or_create_series(
        calc_name="market:spx", params_hash="", params={}, calc_pack="__core__",
    )
    vintages = await cache_store.read_vintages(series_id, obs, obs)
    assert len(vintages) == 1
    assert vintages[0]["source"] == "market:spx"
    assert vintages[0]["knowledge_date"] == kd
    assert vintages[0]["min_obs"] == obs
    assert vintages[0]["max_obs"] == obs


# ---------------------------------------------------------------------------
# Live still wiped on EOD inject
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_eod_inject_clears_live_for_same_date(csv_service, live_store):
    obs = dt.date.today()
    live_store.set("market:spx", obs, 5400.0)
    await csv_service.inject_eod("market:spx", obs, 5401.0)
    assert live_store.get("market:spx", obs) is None
