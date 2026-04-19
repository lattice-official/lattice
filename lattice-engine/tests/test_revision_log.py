"""Tests for :class:`RevisionLog` DAO.

Verify append-via-watermark, query-since-checkpoint semantics, and
monotonic checkpoint advancement.
"""

from __future__ import annotations

import datetime as dt

import pytest
from sqlalchemy import text

from lattice_engine.cache.revision_log import RevisionLog  # noqa: F401
from lattice_engine.cache.watermark import WatermarkStore  # noqa: F401


async def _create_series(session_factory, calc_name: str = "my_nowcast") -> int:
    """Insert a minimal calc_series row so series_revision_checkpoint FK works."""
    async with session_factory() as session:
        async with session.begin():
            row = await session.execute(text("""
                INSERT INTO calc_series
                    (calc_name, params_hash, params_json, calc_pack)
                VALUES (:calc_name, '', '{}'::jsonb, 'test')
                RETURNING id
            """), {"calc_name": calc_name})
            return row.scalar_one()


@pytest.mark.asyncio
async def test_empty_log_returns_no_events(revision_log):
    assert await revision_log.revisions_since("CPI", None) == []
    assert await revision_log.latest_event_ts("CPI") is None


@pytest.mark.asyncio
async def test_revisions_since_null_returns_all(watermark_store, revision_log):
    await watermark_store.record_vintage_event(
        "CPI", dt.date(2026, 1, 31), dt.date(2026, 2, 15)
    )
    await watermark_store.record_vintage_event(
        "CPI", dt.date(2026, 2, 28), dt.date(2026, 3, 15)
    )
    events = await revision_log.revisions_since("CPI", None)
    assert len(events) == 2
    assert [e.obs_date for e in events] == [dt.date(2026, 1, 31), dt.date(2026, 2, 28)]


@pytest.mark.asyncio
async def test_revisions_since_filters_by_checkpoint(watermark_store, revision_log):
    await watermark_store.record_vintage_event(
        "CPI", dt.date(2026, 1, 31), dt.date(2026, 2, 15)
    )
    events_1 = await revision_log.revisions_since("CPI", None)
    assert len(events_1) == 1
    checkpoint = events_1[0].event_ts

    # Add a second event strictly after the checkpoint.
    await watermark_store.record_vintage_event(
        "CPI", dt.date(2026, 2, 28), dt.date(2026, 3, 15)
    )

    events_2 = await revision_log.revisions_since("CPI", checkpoint)
    assert len(events_2) == 1
    assert events_2[0].obs_date == dt.date(2026, 2, 28)


@pytest.mark.asyncio
async def test_checkpoint_upsert_and_monotonicity(revision_log, session_factory):
    series_id = await _create_series(session_factory)
    assert await revision_log.get_checkpoint(series_id, "CPI") is None

    t1 = dt.datetime(2026, 4, 15, tzinfo=dt.timezone.utc)
    t2 = dt.datetime(2026, 4, 20, tzinfo=dt.timezone.utc)
    t0 = dt.datetime(2026, 4, 10, tzinfo=dt.timezone.utc)

    await revision_log.advance_checkpoint(series_id, "CPI", t1)
    assert await revision_log.get_checkpoint(series_id, "CPI") == t1

    # Later ts advances
    await revision_log.advance_checkpoint(series_id, "CPI", t2)
    assert await revision_log.get_checkpoint(series_id, "CPI") == t2

    # Earlier ts is clamped by GREATEST — must not regress.
    await revision_log.advance_checkpoint(series_id, "CPI", t0)
    assert await revision_log.get_checkpoint(series_id, "CPI") == t2


@pytest.mark.asyncio
async def test_checkpoint_per_source_isolation(revision_log, session_factory):
    series_id = await _create_series(session_factory)
    t1 = dt.datetime(2026, 4, 15, tzinfo=dt.timezone.utc)
    t2 = dt.datetime(2026, 4, 20, tzinfo=dt.timezone.utc)

    await revision_log.advance_checkpoint(series_id, "CPI", t1)
    await revision_log.advance_checkpoint(series_id, "GDP", t2)

    assert await revision_log.get_checkpoint(series_id, "CPI") == t1
    assert await revision_log.get_checkpoint(series_id, "GDP") == t2
    assert await revision_log.get_checkpoint(series_id, "SPX") is None


@pytest.mark.asyncio
async def test_latest_event_ts(watermark_store, revision_log):
    assert await revision_log.latest_event_ts("CPI") is None
    await watermark_store.record_vintage_event(
        "CPI", dt.date(2026, 1, 31), dt.date(2026, 2, 15)
    )
    ts = await revision_log.latest_event_ts("CPI")
    assert ts is not None
