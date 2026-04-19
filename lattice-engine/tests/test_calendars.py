"""Unit tests for BusinessDayCalendar + expected_periods."""

from __future__ import annotations

from datetime import date

import pytest

from lattice_engine.calendars import (
    BusinessDayCalendar,
    expected_periods,
    walk_backwards,
)
from lattice_sdk.descriptors import Lookback


@pytest.fixture
def us_cal() -> BusinessDayCalendar:
    """Small US-style calendar covering 2023–2026, two holidays."""
    holidays = {
        date(2024, 1, 1),  # New Year
        date(2024, 7, 4),  # July 4
        date(2025, 1, 1),
        date(2025, 7, 4),
    }
    return BusinessDayCalendar.from_holidays(
        name="us", holidays=holidays,
        start=date(2023, 1, 1), end=date(2026, 12, 31),
    )


class TestBusinessDayCalendar:
    def test_is_business_day_weekday(self, us_cal: BusinessDayCalendar) -> None:
        assert us_cal.is_business_day(date(2025, 6, 2))  # Mon

    def test_is_business_day_weekend(self, us_cal: BusinessDayCalendar) -> None:
        assert not us_cal.is_business_day(date(2025, 6, 7))  # Sat

    def test_is_business_day_holiday(self, us_cal: BusinessDayCalendar) -> None:
        assert not us_cal.is_business_day(date(2025, 1, 1))

    def test_prev_bd_skips_holiday(self, us_cal: BusinessDayCalendar) -> None:
        # Jan 1 2025 is a Wed holiday; prev bd is Dec 31 2024 (Tue).
        assert us_cal.prev_bd_on_or_before(date(2025, 1, 1)) == date(2024, 12, 31)

    def test_next_bd_skips_holiday(self, us_cal: BusinessDayCalendar) -> None:
        # Next bd on or after Jan 1 2025 is Jan 2 (Thu).
        assert us_cal.next_bd_on_or_after(date(2025, 1, 1)) == date(2025, 1, 2)

    def test_walk_backwards_bd(self, us_cal: BusinessDayCalendar) -> None:
        # 5 bd back from Jan 10 2025 (Fri) = Jan 3 2025 (Fri).
        # Jan 10, 9(Thu), 8(Wed), 7(Tue), 6(Mon), 3(Fri).
        assert us_cal.walk_backwards_bd(date(2025, 1, 10), 5) == date(2025, 1, 3)

    def test_business_days_in_range(self, us_cal: BusinessDayCalendar) -> None:
        days = us_cal.business_days_in_range(
            date(2024, 12, 30), date(2025, 1, 6)
        )
        # Dec 30, 31, (Jan 1 holiday), Jan 2, 3, (Sat/Sun), Jan 6.
        assert days == [
            date(2024, 12, 30),
            date(2024, 12, 31),
            date(2025, 1, 2),
            date(2025, 1, 3),
            date(2025, 1, 6),
        ]


class TestExpectedPeriods:
    def test_monthly_anchors(self, us_cal: BusinessDayCalendar) -> None:
        anchors = expected_periods(
            "M", date(2025, 1, 1), date(2025, 4, 30), us_cal,
        )
        # Month-ends, each snapped to prev bd if not one.
        assert anchors == [
            date(2025, 1, 31),
            date(2025, 2, 28),
            date(2025, 3, 31),
            date(2025, 4, 30),
        ]

    def test_quarterly_anchors(self, us_cal: BusinessDayCalendar) -> None:
        anchors = expected_periods(
            "Q", date(2024, 10, 1), date(2025, 12, 31), us_cal,
        )
        assert anchors == [
            date(2024, 12, 31),
            date(2025, 3, 31),
            date(2025, 6, 30),
            date(2025, 9, 30),
            date(2025, 12, 31),
        ]

    def test_annual_anchors(self, us_cal: BusinessDayCalendar) -> None:
        anchors = expected_periods(
            "A", date(2023, 1, 1), date(2025, 12, 31), us_cal,
        )
        assert anchors == [
            date(2023, 12, 29),
            date(2024, 12, 31),
            date(2025, 12, 31),
        ]

    def test_weekly_anchors(self, us_cal: BusinessDayCalendar) -> None:
        # Fridays in Jan 2025. Note Jan 3 is Fri; Jan 31 is Fri.
        anchors = expected_periods(
            "W", date(2025, 1, 1), date(2025, 1, 31), us_cal,
        )
        assert anchors == [
            date(2025, 1, 3),
            date(2025, 1, 10),
            date(2025, 1, 17),
            date(2025, 1, 24),
            date(2025, 1, 31),
        ]

    def test_daily_anchors(self, us_cal: BusinessDayCalendar) -> None:
        anchors = expected_periods(
            "D", date(2024, 12, 30), date(2025, 1, 3), us_cal,
        )
        assert anchors == [
            date(2024, 12, 30),
            date(2024, 12, 31),
            date(2025, 1, 2),
            date(2025, 1, 3),
        ]

    def test_empty_range(self, us_cal: BusinessDayCalendar) -> None:
        assert expected_periods("M", date(2025, 6, 1), date(2025, 5, 31), us_cal) == []


class TestWalkBackwards:
    def test_bd_unit(self, us_cal: BusinessDayCalendar) -> None:
        start, end = walk_backwards(
            (date(2025, 2, 3), date(2025, 2, 28)),
            Lookback(20, "bd"),
            "D",
            us_cal,
        )
        assert end == date(2025, 2, 28)
        # 20 bd back from 2025-02-03 (Mon).
        assert start < date(2025, 2, 3)

    def test_cal_unit(self, us_cal: BusinessDayCalendar) -> None:
        start, end = walk_backwards(
            (date(2025, 6, 1), date(2025, 6, 30)),
            Lookback(30, "cal"),
            "D",
            us_cal,
        )
        assert start == date(2025, 5, 2)

    def test_zero_is_identity(self, us_cal: BusinessDayCalendar) -> None:
        out = (date(2025, 3, 1), date(2025, 3, 31))
        assert walk_backwards(out, Lookback(0, "bd"), "D", us_cal) == out

    def test_months_snaps_forward_to_producer_anchor(
        self, us_cal: BusinessDayCalendar
    ) -> None:
        # 6 months back from 2025-06-01 on a monthly producer: raw
        # 2024-12-01 → snap to next month-end anchor 2024-12-31.
        start, _ = walk_backwards(
            (date(2025, 6, 1), date(2025, 12, 31)),
            Lookback(6, "months"),
            "M",
            us_cal,
        )
        assert start == date(2024, 12, 31)

    def test_obs_non_daily_producer(self, us_cal: BusinessDayCalendar) -> None:
        # 12 monthly observations back from 2025-06-30.
        start, _ = walk_backwards(
            (date(2025, 6, 30), date(2025, 12, 31)),
            Lookback(12, "obs"),
            "M",
            us_cal,
        )
        # 12 anchors before 2025-06-30 on monthly: June 2024.
        assert start == date(2024, 6, 28)
