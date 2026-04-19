"""L4b staleness detection — end-to-end scenarios.

These tests exercise the full pre-pass flow against a real test DB:

1. Routine daily-market-data inject does NOT advance watermark → no false
   staleness on downstream calcs.
2. CPI revision (kd > obs) advances watermark + appends to revision log →
   downstream calcs whose lookback window CONTAINS the revised obs are
   flagged stale and refreshed; calcs whose window does NOT contain it
   are untouched (the surgical L4b behavior).
3. CSV correction via POST /data/inject with kd > obs gives the same
   cascade as econ revisions (unified kd > obs rule).

These tests require Postgres (docker-compose up -d postgres).
"""

from __future__ import annotations

import datetime as dt

import pytest
from sqlalchemy import text


@pytest.mark.asyncio
async def test_revision_log_and_watermark_round_trip(
    watermark_store, revision_log,
):
    """Sanity: record_vintage_event writes to log + watermark, DAO reads back."""
    obs = dt.date(2026, 3, 31)
    kd = dt.date(2026, 4, 15)
    result = await watermark_store.record_vintage_event("econ:CPI", obs, kd)
    assert result.is_revision is True
    assert result.new_watermark == kd

    events = await revision_log.revisions_since("econ:CPI", None)
    assert len(events) == 1
    assert events[0].obs_date == obs
    assert events[0].knowledge_date == kd


@pytest.mark.asyncio
async def test_find_stale_dates_empty_without_revisions(cache_store):
    """No revisions ever recorded → no calc dates flagged stale."""
    series_id = await cache_store.get_or_create_series(
        "rolling_mean_cpi", "hash", {"source": "econ:CPI"}, "lattice-transforms",
    )
    stale = await cache_store.find_stale_dates_l4b(
        series_id, dt.date(2026, 1, 1), dt.date(2026, 12, 31),
    )
    assert stale == []


@pytest.mark.asyncio
async def test_find_stale_dates_isolates_by_obs_window(
    cache_store, watermark_store, session_factory,
):
    """CPI obs=2026-03-12 revision must only flag calc dates whose
    ``[min_obs, max_obs]`` contains 2026-03-12 for source ``econ:CPI``.
    """
    # Create calc series + two vintage rows: one with window that touches
    # the to-be-revised obs, one that doesn't.
    calc_series_id = await cache_store.get_or_create_series(
        "rolling_mean_cpi", "hash", {"source": "econ:CPI"}, "lattice-transforms",
    )
    await cache_store.write_vintage_entries(calc_series_id, [
        {
            "date": dt.date(2026, 1, 31),
            "source": "econ:CPI",
            "knowledge_date": dt.date(2026, 2, 15),
            "min_obs": dt.date(2025, 11, 30),
            "max_obs": dt.date(2026, 1, 31),
        },
        {
            "date": dt.date(2026, 3, 31),
            "source": "econ:CPI",
            "knowledge_date": dt.date(2026, 4, 15),
            "min_obs": dt.date(2026, 1, 31),
            "max_obs": dt.date(2026, 3, 31),
        },
    ])

    # Revision event: CPI obs=2026-03-12, kd=2026-04-15.
    await watermark_store.record_vintage_event(
        "econ:CPI", dt.date(2026, 3, 12), dt.date(2026, 4, 15),
    )

    stale = await cache_store.find_stale_dates_l4b(
        calc_series_id, dt.date(2026, 1, 1), dt.date(2026, 12, 31),
    )
    # Only the calc date whose window COVERS 2026-03-12 is flagged.
    assert stale == [dt.date(2026, 3, 31)]


@pytest.mark.asyncio
async def test_ffill_tail_new_obs_flags_stale(
    cache_store, watermark_store,
):
    """New obs arriving AFTER the previously-consumed max_obs but
    BEFORE the calc date must flag the calc date stale.

    Scenario (user's CPI ffill case): 9am compute for calc_date=4/10
    saw only Feb CPI (max_obs=2/28). At 10am, March CPI (obs=3/31,
    kd=4/10) lands. Under ffill the correlation at calc_date=4/10
    would now use March CPI. The staleness check must flag 4/10.

    The old [min_obs, max_obs] bound would miss this because
    3/31 > max_obs=2/28. The new [min_obs, calc_date] bound catches it.
    """
    calc_series_id = await cache_store.get_or_create_series(
        "corr_aapl_cpi", "h", {}, "lattice-transforms",
    )
    await cache_store.write_vintage_entries(calc_series_id, [
        {
            "date": dt.date(2026, 4, 10),
            "source": "econ:CPI",
            "knowledge_date": dt.date(2026, 3, 11),  # Feb release
            "min_obs": dt.date(2025, 12, 31),
            "max_obs": dt.date(2026, 2, 28),
        },
    ])

    # March CPI arrives: obs=3/31, kd=4/10 (kd > obs -> revision event).
    await watermark_store.record_vintage_event(
        "econ:CPI", dt.date(2026, 3, 31), dt.date(2026, 4, 10),
    )

    stale = await cache_store.find_stale_dates_l4b(
        calc_series_id, dt.date(2026, 1, 1), dt.date(2026, 12, 31),
    )
    assert stale == [dt.date(2026, 4, 10)]


@pytest.mark.asyncio
async def test_pre_window_new_obs_does_not_flag_stale(
    cache_store, watermark_store,
):
    """A revised obs BEFORE the calc's min_obs must NOT flag stale —
    the calc's lookback never reached that far back.
    """
    calc_series_id = await cache_store.get_or_create_series(
        "corr_aapl_cpi_v2", "h", {}, "lattice-transforms",
    )
    await cache_store.write_vintage_entries(calc_series_id, [{
        "date": dt.date(2026, 4, 10),
        "source": "econ:CPI",
        "knowledge_date": dt.date(2026, 3, 11),
        "min_obs": dt.date(2025, 12, 31),
        "max_obs": dt.date(2026, 2, 28),
    }])

    # Revised obs is before min_obs — outside the consumed window.
    await watermark_store.record_vintage_event(
        "econ:CPI", dt.date(2025, 6, 30), dt.date(2026, 4, 10),
    )

    stale = await cache_store.find_stale_dates_l4b(
        calc_series_id, dt.date(2026, 1, 1), dt.date(2026, 12, 31),
    )
    assert stale == []


@pytest.mark.asyncio
async def test_future_obs_does_not_flag_earlier_calc_date(
    cache_store, watermark_store,
):
    """A revised obs AFTER the calc date (obs > calc_date) must NOT flag.

    If a calc was computed for date D=3/15 and an obs with obs_date=3/31
    arrives, the calc at 3/15 couldn't have consumed 3/31 (future data),
    so it must stay valid even though the revision is recorded.
    """
    calc_series_id = await cache_store.get_or_create_series(
        "corr_aapl_cpi_v3", "h", {}, "lattice-transforms",
    )
    await cache_store.write_vintage_entries(calc_series_id, [{
        "date": dt.date(2026, 3, 15),
        "source": "econ:CPI",
        "knowledge_date": dt.date(2026, 3, 11),
        "min_obs": dt.date(2025, 12, 31),
        "max_obs": dt.date(2026, 2, 28),
    }])

    # Revised obs is AFTER the calc date.
    await watermark_store.record_vintage_event(
        "econ:CPI", dt.date(2026, 3, 31), dt.date(2026, 4, 10),
    )

    stale = await cache_store.find_stale_dates_l4b(
        calc_series_id, dt.date(2026, 1, 1), dt.date(2026, 12, 31),
    )
    assert stale == []


@pytest.mark.asyncio
async def test_routine_daily_append_does_not_flag_stale(
    cache_store, watermark_store,
):
    """kd == obs (routine SPX close) must NOT mark downstream stale."""
    calc_series_id = await cache_store.get_or_create_series(
        "rolling_mean_spx", "h", {"source": "market:SPX"}, "lattice-transforms",
    )
    await cache_store.write_vintage_entries(calc_series_id, [{
        "date": dt.date(2026, 4, 17),
        "source": "market:SPX",
        "knowledge_date": dt.date(2026, 4, 17),
        "min_obs": dt.date(2026, 3, 20),
        "max_obs": dt.date(2026, 4, 17),
    }])

    # Daily routine append: kd == obs.
    result = await watermark_store.record_vintage_event(
        "market:SPX", dt.date(2026, 4, 18), dt.date(2026, 4, 18),
    )
    assert result.is_revision is False

    stale = await cache_store.find_stale_dates_l4b(
        calc_series_id, dt.date(2026, 1, 1), dt.date(2026, 12, 31),
    )
    assert stale == []


@pytest.mark.asyncio
async def test_checkpoint_prevents_reprocessing(
    cache_store, watermark_store, revision_log,
):
    """Once a series has reconciled a revision, bumping checkpoint past
    that event means the same stale query returns empty.
    """
    calc_series_id = await cache_store.get_or_create_series(
        "rolling_mean_cpi", "h", {"source": "econ:CPI"}, "pack",
    )
    await cache_store.write_vintage_entries(calc_series_id, [{
        "date": dt.date(2026, 3, 31),
        "source": "econ:CPI",
        "knowledge_date": dt.date(2026, 4, 15),
        "min_obs": dt.date(2026, 1, 31),
        "max_obs": dt.date(2026, 3, 31),
    }])
    await watermark_store.record_vintage_event(
        "econ:CPI", dt.date(2026, 3, 12), dt.date(2026, 4, 15),
    )

    stale_first = await cache_store.find_stale_dates_l4b(
        calc_series_id, dt.date(2026, 1, 1), dt.date(2026, 12, 31),
    )
    assert stale_first == [dt.date(2026, 3, 31)]

    # Advance checkpoint past the revision event.
    latest_ts = await revision_log.latest_event_ts("econ:CPI")
    assert latest_ts is not None
    await revision_log.advance_checkpoint(
        calc_series_id, "econ:CPI", latest_ts,
    )

    stale_second = await cache_store.find_stale_dates_l4b(
        calc_series_id, dt.date(2026, 1, 1), dt.date(2026, 12, 31),
    )
    assert stale_second == []


@pytest.mark.asyncio
async def test_csv_correction_via_inject_cascades(
    cache_store, watermark_store, session_factory,
):
    """Inject a CSV correction with kd > obs -> watermark advances ->
    downstream calc dates that consumed SPX[obs] become stale.
    """
    # Seed a downstream calc with a vintage window covering SPX[2026-04-10].
    calc_series_id = await cache_store.get_or_create_series(
        "rolling_mean_spx", "h", {"source": "market:SPX", "window": 20}, "pack",
    )
    await cache_store.write_vintage_entries(calc_series_id, [{
        "date": dt.date(2026, 4, 11),
        "source": "market:SPX",
        "knowledge_date": dt.date(2026, 4, 11),  # routine-append ancestor
        "min_obs": dt.date(2026, 3, 13),
        "max_obs": dt.date(2026, 4, 11),
    }])

    # Operator discovers an error in SPX[2026-04-10] on 2026-04-17 and
    # re-injects with explicit knowledge_date=2026-04-17 (> obs 2026-04-10).
    await watermark_store.record_vintage_event(
        "market:SPX", dt.date(2026, 4, 10), dt.date(2026, 4, 17),
    )

    stale = await cache_store.find_stale_dates_l4b(
        calc_series_id, dt.date(2026, 1, 1), dt.date(2026, 12, 31),
    )
    assert stale == [dt.date(2026, 4, 11)]
