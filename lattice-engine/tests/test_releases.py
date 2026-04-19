"""Unit tests for the release calendar service (Step 18)."""

from __future__ import annotations

from datetime import date, datetime, time, timezone

import pytest

from lattice_engine.calendars import (
    BusinessDayCalendar,
    CalendarRegistry,
    DEFAULT_CALENDAR,
)
from lattice_engine.releases.models import SourceReleaseSchedule
from lattice_engine.releases.service import (
    ReleaseCalendarService,
    ReleaseCadence,
    ReleaseSlot,
    ReleaseStatus,
    SourceReleaseConfig,
    parse_release_rule,
)


@pytest.fixture
def calendar_registry() -> CalendarRegistry:
    """Registry pre-seeded with a Mon-Fri ``us`` calendar."""
    cal = BusinessDayCalendar.from_holidays(
        name=DEFAULT_CALENDAR,
        holidays=set(),
        start=date(2023, 1, 1),
        end=date(2026, 12, 31),
    )
    registry = CalendarRegistry(date(2023, 1, 1), date(2026, 12, 31))
    registry.register(cal)
    return registry


class TestParseReleaseRule:
    def test_bd_rule(self) -> None:
        c = parse_release_rule("15bd_after_period_end")
        assert c.offset_bd == 15
        assert c.offset_cal is None
        assert c.release_time == time(0, 0)

    def test_cal_rule_with_time(self) -> None:
        c = parse_release_rule("5cal_after_period_end@08:30")
        assert c.offset_bd is None
        assert c.offset_cal == 5
        assert c.release_time == time(8, 30)

    def test_unsupported_rule_raises(self) -> None:
        with pytest.raises(ValueError, match="unsupported release_rule"):
            parse_release_rule("immediately")


class TestReleaseCadenceApply:
    def test_apply_bd_offset(self, calendar_registry: CalendarRegistry) -> None:
        cal = calendar_registry.get()
        # 15 bd after 2025-01-31 (Fri).  Mon-Fri no holidays.
        cadence = ReleaseCadence(
            offset_bd=15, offset_cal=None, release_time=time(0, 0)
        )
        ts = cadence.apply(date(2025, 1, 31), cal)
        assert ts.date() == date(2025, 2, 21)
        assert ts.tzinfo is timezone.utc

    def test_apply_cal_offset_with_time(
        self, calendar_registry: CalendarRegistry
    ) -> None:
        cal = calendar_registry.get()
        cadence = ReleaseCadence(
            offset_bd=None, offset_cal=5, release_time=time(8, 30)
        )
        ts = cadence.apply(date(2025, 1, 31), cal)
        assert ts.date() == date(2025, 2, 5)
        assert ts.hour == 8
        assert ts.minute == 30


class TestStatusLogic:
    """Unit-test the ``_status_for`` helper via a stub service."""

    def _make_service(
        self,
        calendar_registry: CalendarRegistry,
        grace_bd: int,
    ) -> ReleaseCalendarService:
        cfg = SourceReleaseConfig(
            source_prefix="econ",
            frequency="M",
            cadence=None,
            grace_period_bd=grace_bd,
            calendar_name=DEFAULT_CALENDAR,
        )
        return ReleaseCalendarService(
            session_factory=None,  # type: ignore[arg-type]
            calendars=calendar_registry,
            source_configs={"econ": cfg},
        )

    def _make_row(
        self,
        expected: datetime,
        actual: datetime | None = None,
        grace: int | None = None,
    ) -> SourceReleaseSchedule:
        row = SourceReleaseSchedule()
        row.id = 1
        row.source = "econ:cpi"
        row.observation_period = date(2025, 1, 31)
        row.expected_release_ts = expected
        row.actual_release_ts = actual
        row.grace_period_bd = grace
        row.last_alerted_at = None
        return row

    def test_not_yet_due(self, calendar_registry: CalendarRegistry) -> None:
        svc = self._make_service(calendar_registry, grace_bd=0)
        row = self._make_row(
            expected=datetime(2025, 2, 21, 9, 0, tzinfo=timezone.utc),
        )
        now = datetime(2025, 2, 20, 9, 0, tzinfo=timezone.utc)
        assert svc._status_for(row, now) is ReleaseStatus.NOT_YET_DUE

    def test_on_time(self, calendar_registry: CalendarRegistry) -> None:
        svc = self._make_service(calendar_registry, grace_bd=3)
        expected = datetime(2025, 2, 21, 9, 0, tzinfo=timezone.utc)
        actual = datetime(2025, 2, 21, 9, 5, tzinfo=timezone.utc)
        row = self._make_row(expected=expected, actual=actual)
        now = datetime(2025, 2, 22, tzinfo=timezone.utc)
        assert svc._status_for(row, now) is ReleaseStatus.ON_TIME

    def test_late_after_grace(self, calendar_registry: CalendarRegistry) -> None:
        svc = self._make_service(calendar_registry, grace_bd=0)
        expected = datetime(2025, 2, 21, 9, 0, tzinfo=timezone.utc)
        row = self._make_row(expected=expected)
        # now is past expected but no actual yet → LATE until grace elapses.
        now = datetime(2025, 2, 21, 10, 0, tzinfo=timezone.utc)
        assert svc._status_for(row, now) is ReleaseStatus.MISSING  # grace=0

    def test_late_arrived_after_deadline(
        self, calendar_registry: CalendarRegistry
    ) -> None:
        svc = self._make_service(calendar_registry, grace_bd=0)
        expected = datetime(2025, 2, 21, 9, 0, tzinfo=timezone.utc)
        actual = datetime(2025, 2, 22, 9, 0, tzinfo=timezone.utc)
        row = self._make_row(expected=expected, actual=actual)
        now = datetime(2025, 2, 23, tzinfo=timezone.utc)
        assert svc._status_for(row, now) is ReleaseStatus.LATE

    def test_row_grace_overrides_config(
        self, calendar_registry: CalendarRegistry
    ) -> None:
        svc = self._make_service(calendar_registry, grace_bd=0)
        expected = datetime(2025, 2, 21, 9, 0, tzinfo=timezone.utc)
        # Per-row override: 5 bd grace (vs config default of 0).
        row = self._make_row(expected=expected, grace=5)
        now = datetime(2025, 2, 24, tzinfo=timezone.utc)
        # Within 5 bd → LATE (not MISSING).
        assert svc._status_for(row, now) is ReleaseStatus.LATE


class TestMaterializeFromConfig:
    def test_materialize_monthly(
        self, calendar_registry: CalendarRegistry
    ) -> None:
        cfg = SourceReleaseConfig(
            source_prefix="econ",
            frequency="M",
            cadence=parse_release_rule("15bd_after_period_end"),
            grace_period_bd=3,
            calendar_name=DEFAULT_CALENDAR,
        )
        svc = ReleaseCalendarService(
            session_factory=None,  # type: ignore[arg-type]
            calendars=calendar_registry,
            source_configs={"econ": cfg},
        )
        slots = svc.materialize_from_config(
            source="econ:cpi",
            start=date(2025, 1, 1),
            end=date(2025, 4, 30),
        )
        # Monthly periods Jan–Apr → 4 slots.
        assert len(slots) == 4
        assert {s.observation_period for s in slots} == {
            date(2025, 1, 31),
            date(2025, 2, 28),
            date(2025, 3, 31),
            date(2025, 4, 30),
        }
        # Every slot carries the config's grace default.
        for s in slots:
            assert s.grace_period_bd == 3

    def test_no_cadence_returns_empty(
        self, calendar_registry: CalendarRegistry
    ) -> None:
        cfg = SourceReleaseConfig(
            source_prefix="econ",
            frequency="M",
            cadence=None,
            grace_period_bd=3,
            calendar_name=DEFAULT_CALENDAR,
        )
        svc = ReleaseCalendarService(
            session_factory=None,  # type: ignore[arg-type]
            calendars=calendar_registry,
            source_configs={"econ": cfg},
        )
        assert svc.materialize_from_config(
            "econ:cpi", date(2025, 1, 1), date(2025, 3, 31),
        ) == []
