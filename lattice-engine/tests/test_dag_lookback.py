"""Tests for lookback heuristic and range utilities."""

from __future__ import annotations

from datetime import date

from lattice_engine.dag.lookback import estimate_calendar_days_for_lookback, widen_range


class TestEstimateCalendarDays:
    def test_zero_lookback(self) -> None:
        assert estimate_calendar_days_for_lookback(0) == 0

    def test_negative_lookback(self) -> None:
        assert estimate_calendar_days_for_lookback(-5) == 0

    def test_small_lookback(self) -> None:
        # 5 * 1.6 = 8.0 -> 8
        assert estimate_calendar_days_for_lookback(5) == 8

    def test_typical_lookback(self) -> None:
        # 20 * 1.6 = 32.0 -> 32
        assert estimate_calendar_days_for_lookback(20) == 32

    def test_large_lookback(self) -> None:
        # 60 * 1.6 = 96.0 -> 96
        assert estimate_calendar_days_for_lookback(60) == 96

    def test_fractional_rounds_up(self) -> None:
        # 7 * 1.6 = 11.2 -> ceil -> 12
        assert estimate_calendar_days_for_lookback(7) == 12

    def test_custom_buffer(self) -> None:
        # 10 * 2.0 = 20
        assert estimate_calendar_days_for_lookback(10, buffer=2.0) == 20

    def test_lookback_one(self) -> None:
        # 1 * 1.6 = 1.6 -> ceil -> 2
        assert estimate_calendar_days_for_lookback(1) == 2


class TestWidenRange:
    def test_identity(self) -> None:
        r = (date(2025, 1, 1), date(2025, 12, 31))
        assert widen_range(r, r) == r

    def test_existing_wider(self) -> None:
        existing = (date(2024, 1, 1), date(2025, 12, 31))
        new = (date(2025, 1, 1), date(2025, 6, 30))
        assert widen_range(existing, new) == existing

    def test_new_wider(self) -> None:
        existing = (date(2025, 3, 1), date(2025, 9, 30))
        new = (date(2025, 1, 1), date(2025, 12, 31))
        assert widen_range(existing, new) == new

    def test_overlap_extends_both(self) -> None:
        existing = (date(2025, 3, 1), date(2025, 9, 30))
        new = (date(2025, 1, 1), date(2025, 6, 30))
        assert widen_range(existing, new) == (date(2025, 1, 1), date(2025, 9, 30))

    def test_no_overlap(self) -> None:
        existing = (date(2025, 1, 1), date(2025, 3, 31))
        new = (date(2025, 7, 1), date(2025, 12, 31))
        assert widen_range(existing, new) == (date(2025, 1, 1), date(2025, 12, 31))
