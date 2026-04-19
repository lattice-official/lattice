"""Tests for :class:`WatermarkStore`.

Exercise the kd>obs gating rule, in-memory/DB consistency, startup reload,
and the multi-source max helper.
"""

from __future__ import annotations

import datetime as dt

import pytest
from sqlalchemy import text

from lattice_engine.cache.watermark import WatermarkStore


@pytest.mark.asyncio
async def test_load_empty_db(watermark_store):
    """Fresh DB has no watermarks."""
    assert watermark_store.get("macrobond:CPI") is None
    assert watermark_store.get_max_watermark(["a", "b"]) is None


@pytest.mark.asyncio
async def test_record_routine_append_is_noop(watermark_store, session_factory):
    """``kd == obs`` (routine daily append) must not advance watermark or log."""
    obs = dt.date(2026, 4, 18)
    result = await watermark_store.record_vintage_event("market:spx", obs, obs)

    assert result.is_revision is False
    assert result.watermark_advanced is False
    assert watermark_store.get("market:spx") is None

    async with session_factory() as session:
        log_count = (await session.execute(
            text("SELECT COUNT(*) FROM source_revision_log")
        )).scalar_one()
        wm_count = (await session.execute(
            text("SELECT COUNT(*) FROM source_watermark")
        )).scalar_one()
    assert log_count == 0
    assert wm_count == 0


@pytest.mark.asyncio
async def test_record_revision_advances_watermark(watermark_store, session_factory):
    """``kd > obs`` (revision) writes log + advances watermark."""
    obs = dt.date(2026, 3, 31)
    kd = dt.date(2026, 4, 15)
    result = await watermark_store.record_vintage_event("macrobond:CPI", obs, kd)

    assert result.is_revision is True
    assert result.watermark_advanced is True
    assert result.new_watermark == kd
    assert watermark_store.get("macrobond:CPI") == kd

    async with session_factory() as session:
        log_row = (await session.execute(
            text("SELECT source, obs_date, knowledge_date FROM source_revision_log")
        )).fetchone()
        wm_row = (await session.execute(
            text("SELECT source, watermark FROM source_watermark")
        )).fetchone()

    assert log_row == ("macrobond:CPI", obs, kd)
    assert wm_row == ("macrobond:CPI", kd)


@pytest.mark.asyncio
async def test_earlier_kd_does_not_regress_watermark(watermark_store):
    """A second revision with earlier kd must not move watermark backward."""
    src = "macrobond:CPI"
    await watermark_store.record_vintage_event(src, dt.date(2026, 3, 31), dt.date(2026, 4, 15))
    result = await watermark_store.record_vintage_event(
        src, dt.date(2026, 3, 31), dt.date(2026, 4, 10)
    )
    assert result.is_revision is True  # still kd > obs
    assert result.new_watermark == dt.date(2026, 4, 15)
    assert result.watermark_advanced is False
    assert watermark_store.get(src) == dt.date(2026, 4, 15)


@pytest.mark.asyncio
async def test_later_kd_advances_watermark(watermark_store):
    src = "macrobond:CPI"
    await watermark_store.record_vintage_event(src, dt.date(2026, 3, 31), dt.date(2026, 4, 15))
    result = await watermark_store.record_vintage_event(
        src, dt.date(2026, 3, 31), dt.date(2026, 4, 30)
    )
    assert result.watermark_advanced is True
    assert watermark_store.get(src) == dt.date(2026, 4, 30)


@pytest.mark.asyncio
async def test_load_rebuilds_in_memory_dict(session_factory):
    """``load()`` populates from DB — survives process restart."""
    a = WatermarkStore(session_factory)
    await a.load()
    await a.record_vintage_event("CPI", dt.date(2026, 1, 31), dt.date(2026, 2, 15))
    await a.record_vintage_event("GDP", dt.date(2025, 12, 31), dt.date(2026, 3, 28))

    # Second store instance simulates a fresh process.
    b = WatermarkStore(session_factory)
    await b.load()
    assert b.get("CPI") == dt.date(2026, 2, 15)
    assert b.get("GDP") == dt.date(2026, 3, 28)


@pytest.mark.asyncio
async def test_get_max_watermark_across_sources(watermark_store):
    await watermark_store.record_vintage_event("CPI", dt.date(2026, 3, 31), dt.date(2026, 4, 15))
    await watermark_store.record_vintage_event("GDP", dt.date(2025, 12, 31), dt.date(2026, 3, 28))

    # Mix of known + unknown — unknown sources skipped.
    assert watermark_store.get_max_watermark(["CPI", "GDP", "SPX"]) == dt.date(2026, 4, 15)
    assert watermark_store.get_max_watermark(["SPX", "FEDFUNDS"]) is None
    assert watermark_store.get_max_watermark(["GDP"]) == dt.date(2026, 3, 28)


@pytest.mark.asyncio
async def test_multiple_sources_independent(watermark_store):
    """Watermarks don't leak across sources."""
    await watermark_store.record_vintage_event("CPI", dt.date(2026, 3, 31), dt.date(2026, 4, 15))
    assert watermark_store.get("CPI") == dt.date(2026, 4, 15)
    assert watermark_store.get("GDP") is None
