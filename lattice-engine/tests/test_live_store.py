"""Unit tests for the LiveDataStore."""

from __future__ import annotations

from datetime import date, timedelta

from lattice_engine.core.live_store import LiveDataStore


class TestSetGet:
    def test_round_trip(self) -> None:
        store = LiveDataStore()
        store.set("market_data:aapl_close", date(2026, 4, 11), 4.25)
        point = store.get("market_data:aapl_close", date(2026, 4, 11))
        assert point is not None
        assert point.value == 4.25
        assert point.date == date(2026, 4, 11)

    def test_get_missing_returns_none(self) -> None:
        store = LiveDataStore()
        assert store.get("market_data:foo", date(2026, 1, 1)) is None

    def test_overwrite(self) -> None:
        store = LiveDataStore()
        store.set("market_data:x", date(2026, 1, 1), 1.0)
        store.set("market_data:x", date(2026, 1, 1), 2.0)
        point = store.get("market_data:x", date(2026, 1, 1))
        assert point is not None
        assert point.value == 2.0

    def test_different_dates_independent(self) -> None:
        store = LiveDataStore()
        store.set("market_data:x", date(2026, 1, 1), 1.0)
        store.set("market_data:x", date(2026, 1, 2), 2.0)
        p1 = store.get("market_data:x", date(2026, 1, 1))
        p2 = store.get("market_data:x", date(2026, 1, 2))
        assert p1 is not None and p1.value == 1.0
        assert p2 is not None and p2.value == 2.0


class TestTTL:
    def test_expired_point_returns_none(self) -> None:
        store = LiveDataStore(default_ttl=timedelta(seconds=0))
        store.set("market_data:x", date(2026, 1, 1), 1.0)
        # TTL is 0 seconds, so the point is immediately expired
        assert store.get("market_data:x", date(2026, 1, 1)) is None

    def test_non_expired_point_returned(self) -> None:
        store = LiveDataStore(default_ttl=timedelta(hours=24))
        store.set("market_data:x", date(2026, 1, 1), 1.0)
        assert store.get("market_data:x", date(2026, 1, 1)) is not None


class TestClearForSource:
    def test_clears_specific_key(self) -> None:
        store = LiveDataStore()
        store.set("market_data:x", date(2026, 1, 1), 1.0)
        store.set("market_data:x", date(2026, 1, 2), 2.0)
        store.clear_for_source("market_data:x", date(2026, 1, 1))
        assert store.get("market_data:x", date(2026, 1, 1)) is None
        assert store.get("market_data:x", date(2026, 1, 2)) is not None

    def test_clear_nonexistent_is_noop(self) -> None:
        store = LiveDataStore()
        store.clear_for_source("market_data:x", date(2026, 1, 1))  # no error


class TestGetStatus:
    def test_returns_latest_point(self) -> None:
        store = LiveDataStore()
        store.set("market_data:x", date(2026, 1, 1), 1.0)
        store.set("market_data:x", date(2026, 1, 2), 2.0)
        point = store.get_status("market_data:x")
        assert point is not None
        # Latest key is the most recently set
        assert point.value == 2.0

    def test_returns_none_for_unknown(self) -> None:
        store = LiveDataStore()
        assert store.get_status("market_data:x") is None

    def test_returns_none_after_expiry(self) -> None:
        store = LiveDataStore(default_ttl=timedelta(seconds=0))
        store.set("market_data:x", date(2026, 1, 1), 1.0)
        assert store.get_status("market_data:x") is None


class TestGetAllSources:
    def test_returns_distinct_sources(self) -> None:
        store = LiveDataStore()
        store.set("market_data:a", date(2026, 1, 1), 1.0)
        store.set("market_data:b", date(2026, 1, 1), 2.0)
        store.set("market_data:a", date(2026, 1, 2), 3.0)
        sources = store.get_all_sources()
        assert sources == ["market_data:a", "market_data:b"]

    def test_excludes_expired(self) -> None:
        store = LiveDataStore(default_ttl=timedelta(seconds=0))
        store.set("market_data:x", date(2026, 1, 1), 1.0)
        assert store.get_all_sources() == []

    def test_empty_store(self) -> None:
        store = LiveDataStore()
        assert store.get_all_sources() == []
