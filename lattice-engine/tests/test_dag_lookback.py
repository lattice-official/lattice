"""Tests for resolve_window + expand_backwards + widen_range."""

from __future__ import annotations

from datetime import date

import pytest

from lattice_engine.calendars import BusinessDayCalendar
from lattice_engine.dag.lookback import expand_backwards, resolve_window, widen_range
from lattice_sdk.descriptors import Lookback


@pytest.fixture
def cal() -> BusinessDayCalendar:
    """Mon-Fri calendar for 2020-2028 with a couple of US-style holidays."""
    return BusinessDayCalendar.from_holidays(
        name="test",
        holidays={date(2025, 1, 1), date(2025, 7, 4), date(2024, 12, 25)},
        start=date(2020, 1, 1),
        end=date(2028, 12, 31),
    )


class TestResolveWindow:
    def test_bd_lookback_daily_producer(self, cal: BusinessDayCalendar) -> None:
        window = resolve_window(
            (date(2025, 2, 3), date(2025, 2, 28)),
            Lookback(20, "bd"),
            "D",
            cal,
        )
        # 20 bd before 2025-02-03 (skipping Jan 1 holiday).
        assert window[1] == date(2025, 2, 28)
        assert window[0] < window[1]

    def test_zero_lookback_returns_output_range(self, cal: BusinessDayCalendar) -> None:
        out = (date(2025, 6, 1), date(2025, 6, 30))
        assert resolve_window(out, Lookback(0, "bd"), "D", cal) == out

    def test_obs_lookback_monthly_producer(self, cal: BusinessDayCalendar) -> None:
        # 12 month-ends back from 2025-06-30 on a monthly grid.
        window = resolve_window(
            (date(2025, 6, 30), date(2025, 12, 31)),
            Lookback(12, "obs"),
            "M",
            cal,
        )
        # 12 month anchors strictly before 2025-06-30: the 12th one back
        # lands on June 2024 month-end (2024-06-28 is the Mon-Fri snap).
        assert window[0] == date(2024, 6, 28)

    def test_cal_lookback(self, cal: BusinessDayCalendar) -> None:
        window = resolve_window(
            (date(2025, 6, 1), date(2025, 6, 30)),
            Lookback(30, "cal"),
            "D",
            cal,
        )
        assert window[0] == date(2025, 5, 2)  # 2025-06-01 − 30 days
        assert window[1] == date(2025, 6, 30)

    def test_months_lookback_snaps_to_producer_anchor(
        self, cal: BusinessDayCalendar
    ) -> None:
        # 6 months back from 2025-06-01 on a monthly grid.
        window = resolve_window(
            (date(2025, 6, 1), date(2025, 12, 31)),
            Lookback(6, "months"),
            "M",
            cal,
        )
        # Raw: 2024-12-01 → snap forward to 2024-12-31.
        assert window[0] == date(2024, 12, 31)

    def test_leap_year_feb(self, cal: BusinessDayCalendar) -> None:
        window = resolve_window(
            (date(2024, 3, 1), date(2024, 3, 31)),
            Lookback(1, "months"),
            "M",
            cal,
        )
        assert window[0] == date(2024, 2, 29)

    def test_year_boundary_bd(self, cal: BusinessDayCalendar) -> None:
        # 10 bd back from Jan 5 crosses year boundary; Jan 1 is a holiday.
        window = resolve_window(
            (date(2025, 1, 15), date(2025, 1, 31)),
            Lookback(10, "bd"),
            "D",
            cal,
        )
        assert window[0] < date(2025, 1, 1)


class TestExpandBackwards:
    def test_anchor_only(self, cal: BusinessDayCalendar) -> None:
        start = expand_backwards(
            date(2025, 2, 3), Lookback(5, "bd"), "D", cal,
        )
        assert start < date(2025, 2, 3)

    def test_zero_returns_anchor(self, cal: BusinessDayCalendar) -> None:
        assert (
            expand_backwards(
                date(2025, 6, 1), Lookback(0, "bd"), "D", cal,
            )
            == date(2025, 6, 1)
        )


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
