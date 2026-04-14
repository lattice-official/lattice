"""Tests for the PostgreSQL-backed CacheStore."""

from __future__ import annotations

import datetime
import time

import pandas as pd
import pytest

from lattice_engine.cache.store import CacheStatus, CacheStore, GapResult

pytestmark = pytest.mark.asyncio

D = datetime.date


# ---------------------------------------------------------------------------
# get_or_create_series
# ---------------------------------------------------------------------------


class TestGetOrCreateSeries:
    async def test_creates_new_series(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "rolling_std", "abc123", {"window": 20}, "lattice-transforms"
        )
        assert isinstance(sid, int)
        assert sid > 0

    async def test_idempotent(self, cache_store: CacheStore) -> None:
        sid1 = await cache_store.get_or_create_series(
            "rolling_std", "abc123", {"window": 20}, "lattice-transforms"
        )
        sid2 = await cache_store.get_or_create_series(
            "rolling_std", "abc123", {"window": 20}, "lattice-transforms"
        )
        assert sid1 == sid2

    async def test_different_hash_creates_different_series(
        self, cache_store: CacheStore
    ) -> None:
        sid1 = await cache_store.get_or_create_series(
            "rolling_std", "hash_a", {"window": 20}, "pack"
        )
        sid2 = await cache_store.get_or_create_series(
            "rolling_std", "hash_b", {"window": 60}, "pack"
        )
        assert sid1 != sid2


# ---------------------------------------------------------------------------
# detect_gaps
# ---------------------------------------------------------------------------


class TestDetectGaps:
    async def test_full_miss_never_computed(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "calc_a", "h1", {}, "pack"
        )
        gap = await cache_store.detect_gaps(sid, D(2024, 1, 1), D(2024, 6, 30))
        assert gap.status == CacheStatus.FULL_MISS
        assert gap.cached_from is None
        assert gap.cached_to is None
        assert gap.gap_before is None
        assert gap.gap_after is None

    async def test_full_hit(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "calc_b", "h2", {}, "pack"
        )
        data = _make_series(D(2024, 1, 1), D(2024, 6, 30))
        await cache_store.write(sid, data)

        gap = await cache_store.detect_gaps(sid, D(2024, 2, 1), D(2024, 5, 31))
        assert gap.status == CacheStatus.FULL_HIT
        assert gap.gap_before is None
        assert gap.gap_after is None

    async def test_full_hit_exact_range(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "calc_exact", "h_ex", {}, "pack"
        )
        data = _make_series(D(2024, 1, 1), D(2024, 6, 30))
        await cache_store.write(sid, data)

        # Request exactly [first_bday, last_bday] of the written data
        first_date = data.index.min().date()
        last_date = data.index.max().date()
        gap = await cache_store.detect_gaps(sid, first_date, last_date)
        assert gap.status == CacheStatus.FULL_HIT

    async def test_partial_right_extension(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "calc_c", "h3", {}, "pack"
        )
        data = _make_series(D(2024, 1, 1), D(2024, 6, 30))
        await cache_store.write(sid, data)

        last_cached = data.index.max().date()  # last business day in range
        gap = await cache_store.detect_gaps(sid, D(2024, 1, 1), D(2024, 12, 31))
        assert gap.status == CacheStatus.PARTIAL
        assert gap.gap_before is None
        assert gap.gap_after is not None
        assert gap.gap_after[0] == last_cached + datetime.timedelta(days=1)

    async def test_partial_left_extension(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "calc_d", "h4", {}, "pack"
        )
        data = _make_series(D(2024, 7, 1), D(2024, 12, 31))
        await cache_store.write(sid, data)

        first_cached = data.index.min().date()
        last_cached = data.index.max().date()
        gap = await cache_store.detect_gaps(sid, D(2024, 1, 1), last_cached)
        assert gap.status == CacheStatus.PARTIAL
        assert gap.gap_before is not None
        assert gap.gap_before[0] == D(2024, 1, 1)
        assert gap.gap_before[1] == first_cached - datetime.timedelta(days=1)
        assert gap.gap_after is None

    async def test_partial_both_sides(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "calc_e", "h5", {}, "pack"
        )
        data = _make_series(D(2024, 4, 1), D(2024, 9, 30))
        await cache_store.write(sid, data)

        first_cached = data.index.min().date()
        last_cached = data.index.max().date()
        gap = await cache_store.detect_gaps(sid, D(2024, 1, 1), D(2024, 12, 31))
        assert gap.status == CacheStatus.PARTIAL
        assert gap.gap_before is not None
        assert gap.gap_before[0] == D(2024, 1, 1)
        assert gap.gap_before[1] == first_cached - datetime.timedelta(days=1)
        assert gap.gap_after is not None
        assert gap.gap_after[0] == last_cached + datetime.timedelta(days=1)
        assert gap.gap_after[1] == D(2024, 12, 31)


# ---------------------------------------------------------------------------
# write + read round-trip
# ---------------------------------------------------------------------------


class TestWriteRead:
    async def test_round_trip(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "rt_calc", "rth", {}, "pack"
        )
        data = _make_series(D(2024, 1, 1), D(2024, 3, 31))
        await cache_store.write(sid, data)

        first_date = data.index.min().date()
        last_date = data.index.max().date()
        result = await cache_store.read(sid, first_date, last_date)
        assert result is not None
        assert len(result) == len(data)
        # Values must match exactly; index dtype may differ (s vs us resolution)
        assert list(result.values) == list(data.values)
        assert [d.date() for d in result.index] == [d.date() for d in data.index]

    async def test_read_empty_range(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "empty_calc", "eh", {}, "pack"
        )
        result = await cache_store.read(sid, D(2024, 1, 1), D(2024, 12, 31))
        assert result is None

    async def test_read_partial_range(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "partial_calc", "ph", {}, "pack"
        )
        data = _make_series(D(2024, 1, 1), D(2024, 6, 30))
        await cache_store.write(sid, data)

        result = await cache_store.read(sid, D(2024, 3, 1), D(2024, 4, 30))
        assert result is not None
        assert result.index.min().date() >= D(2024, 3, 1)
        assert result.index.max().date() <= D(2024, 4, 30)


# ---------------------------------------------------------------------------
# write upsert behavior
# ---------------------------------------------------------------------------


class TestUpsert:
    async def test_upsert_overlapping_dates(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "upsert_calc", "uh", {}, "pack"
        )

        # Write Jan-Mar with value 1.0 for each date
        data1 = _make_series(D(2024, 1, 1), D(2024, 3, 31), value=1.0)
        await cache_store.write(sid, data1)

        # Write Mar-Jun with value 2.0 — Mar dates should be updated
        data2 = _make_series(D(2024, 3, 1), D(2024, 6, 30), value=2.0)
        await cache_store.write(sid, data2)

        # Read Jan-Feb: should be 1.0
        jan_feb = await cache_store.read(sid, D(2024, 1, 1), D(2024, 2, 29))
        assert jan_feb is not None
        assert all(v == 1.0 for v in jan_feb.values)

        # Read March: should be 2.0 (updated)
        march = await cache_store.read(sid, D(2024, 3, 1), D(2024, 3, 31))
        assert march is not None
        assert all(v == 2.0 for v in march.values)

        # Read Apr-Jun: should be 2.0 (new)
        apr_jun = await cache_store.read(sid, D(2024, 4, 1), D(2024, 6, 30))
        assert apr_jun is not None
        assert all(v == 2.0 for v in apr_jun.values)


# ---------------------------------------------------------------------------
# write range metadata
# ---------------------------------------------------------------------------


class TestRangeMetadata:
    async def test_first_write_sets_range(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "range_calc", "rng1", {}, "pack"
        )
        data = _make_series(D(2024, 1, 1), D(2024, 6, 30))
        await cache_store.write(sid, data)

        cf, ct = await cache_store.read_full_range(sid)
        assert cf == data.index.min().date()
        assert ct == data.index.max().date()

    async def test_range_grows_on_extension(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "grow_calc", "rng2", {}, "pack"
        )
        data1 = _make_series(D(2024, 1, 1), D(2024, 6, 30))
        await cache_store.write(sid, data1)

        cf, ct = await cache_store.read_full_range(sid)
        assert cf == data1.index.min().date()
        assert ct == data1.index.max().date()

        # Extend right
        data2 = _make_series(D(2024, 7, 1), D(2024, 12, 31))
        await cache_store.write(sid, data2)

        cf, ct = await cache_store.read_full_range(sid)
        assert cf == data1.index.min().date()
        assert ct == data2.index.max().date()

    async def test_range_does_not_shrink(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "noshrink_calc", "rng3", {}, "pack"
        )
        full_data = _make_series(D(2024, 1, 1), D(2024, 12, 31))
        await cache_store.write(sid, full_data)

        # Write within existing range
        await cache_store.write(sid, _make_series(D(2024, 3, 1), D(2024, 4, 30)))

        cf, ct = await cache_store.read_full_range(sid)
        assert cf == full_data.index.min().date()
        assert ct == full_data.index.max().date()

    async def test_range_extends_left(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "left_calc", "rng4", {}, "pack"
        )
        data_right = _make_series(D(2024, 7, 1), D(2024, 12, 31))
        data_left = _make_series(D(2024, 1, 1), D(2024, 6, 30))
        await cache_store.write(sid, data_right)
        await cache_store.write(sid, data_left)

        cf, ct = await cache_store.read_full_range(sid)
        assert cf == data_left.index.min().date()
        assert ct == data_right.index.max().date()


# ---------------------------------------------------------------------------
# read_full_range
# ---------------------------------------------------------------------------


class TestReadFullRange:
    async def test_returns_none_for_new_series(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "new_calc", "new_h", {}, "pack"
        )
        cf, ct = await cache_store.read_full_range(sid)
        assert cf is None
        assert ct is None

    async def test_returns_boundaries_after_write(
        self, cache_store: CacheStore
    ) -> None:
        sid = await cache_store.get_or_create_series(
            "bounds_calc", "bh", {}, "pack"
        )
        await cache_store.write(sid, _make_series(D(2024, 3, 15), D(2024, 9, 20)))
        cf, ct = await cache_store.read_full_range(sid)
        assert cf == D(2024, 3, 15)
        assert ct == D(2024, 9, 20)


# ---------------------------------------------------------------------------
# intermediate nodes (same mechanism, different calc_name/params_hash)
# ---------------------------------------------------------------------------


class TestIntermediateNodes:
    async def test_independent_cache_entries(self, cache_store: CacheStore) -> None:
        sid1 = await cache_store.get_or_create_series(
            "rolling_std", "hash_a", {"window": 20}, "transforms"
        )
        sid2 = await cache_store.get_or_create_series(
            "zscore", "hash_b", {"window": 60}, "transforms"
        )
        assert sid1 != sid2

        data1 = _make_series(D(2024, 1, 1), D(2024, 6, 30))
        data2 = _make_series(D(2024, 3, 1), D(2024, 9, 30))
        await cache_store.write(sid1, data1)
        await cache_store.write(sid2, data2)

        # series1: request within cached range → full hit
        gap1 = await cache_store.detect_gaps(
            sid1, data1.index.min().date(), data1.index.max().date()
        )
        assert gap1.status == CacheStatus.FULL_HIT

        # series2: request extends both sides → partial
        gap2 = await cache_store.detect_gaps(sid2, D(2024, 1, 1), D(2024, 12, 31))
        assert gap2.status == CacheStatus.PARTIAL
        assert gap2.gap_before is not None
        assert gap2.gap_after is not None


# ---------------------------------------------------------------------------
# performance
# ---------------------------------------------------------------------------


class TestPerformance:
    async def test_read_252_rows_under_50ms(self, cache_store: CacheStore) -> None:
        sid = await cache_store.get_or_create_series(
            "perf_calc", "perf_h", {}, "pack"
        )
        # Generate ~252 business-day-like data points
        dates = pd.bdate_range("2024-01-01", periods=252)
        data = pd.Series(range(252), index=dates, dtype=float)
        await cache_store.write(sid, data)

        start = time.monotonic()
        result = await cache_store.read(
            sid, D(2024, 1, 1), D(2024, 12, 31)
        )
        elapsed_ms = (time.monotonic() - start) * 1000

        assert result is not None
        assert len(result) == 252
        assert elapsed_ms < 50, f"Read took {elapsed_ms:.1f}ms, expected < 50ms"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _make_series(
    start: datetime.date,
    end: datetime.date,
    value: float = 100.0,
) -> pd.Series:
    """Create a daily pd.Series covering [start, end] (calendar days)."""
    dates = pd.date_range(start, end, freq="B")  # business days
    return pd.Series(value, index=dates, dtype=float)
