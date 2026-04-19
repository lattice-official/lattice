"""Business-day calendar + period anchor helpers.

A :class:`BusinessDayCalendar` is an immutable, sorted set of business days
for a named calendar (e.g. ``"us"``, ``"uk"``).  It is built from DB-seeded
holidays: weekdays in the requested range minus rows in
``calendar_holidays`` for the named calendar.

:class:`CalendarRegistry` loads all named calendars once at engine startup
and serves them to the resolver, cache, and release-calendar modules.

The top-level helpers :func:`expected_periods` and :func:`walk_backwards`
are the surface that the DAG resolver (lookback propagation), cache layer
(frequency-aware gap detection), and release-calendar config (slot
materialization) all consume.  Each of those callers carries a
:class:`BusinessDayCalendar` — no hidden global state.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from datetime import date, timedelta

from dateutil.relativedelta import relativedelta
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lattice_engine.calendars.models import CalendarHoliday
from lattice_sdk.descriptors import Frequency, Lookback, LookbackUnit


DEFAULT_CALENDAR = "us"
"""The calendar used when a source or calc does not declare one."""


_MAX_BACKWARD_CAL_DAYS = 365 * 10
"""Safety cap when materializing a calendar backward from an anchor."""


@dataclass(frozen=True)
class BusinessDayCalendar:
    """Immutable sorted list of business days for a named calendar.

    Typically constructed via :meth:`CalendarRegistry.get` which materializes
    the day set over a range sufficient for the engine's working horizon.
    For ad-hoc use, build one from an explicit holiday set via :meth:`from_holidays`.
    """

    name: str
    days: tuple[date, ...]  # sorted ascending, all business days

    @classmethod
    def from_holidays(
        cls, name: str, holidays: set[date], start: date, end: date
    ) -> "BusinessDayCalendar":
        """Build a calendar covering ``[start, end]`` as Mon-Fri minus *holidays*."""
        if start > end:
            raise ValueError(f"start {start} after end {end}")
        days: list[date] = []
        cursor = start
        one = timedelta(days=1)
        while cursor <= end:
            if cursor.weekday() < 5 and cursor not in holidays:
                days.append(cursor)
            cursor += one
        return cls(name=name, days=tuple(days))

    # -- point queries ---------------------------------------------------

    def is_business_day(self, d: date) -> bool:
        """True iff *d* falls inside the materialized range and is a business day."""
        idx = bisect.bisect_left(self.days, d)
        return idx < len(self.days) and self.days[idx] == d

    def next_bd_on_or_after(self, d: date) -> date:
        """Smallest business day ``>= d``.  Raises if *d* is beyond range."""
        idx = bisect.bisect_left(self.days, d)
        if idx >= len(self.days):
            raise IndexError(
                f"calendar '{self.name}' exhausted at {d}; "
                f"extend the materialization range"
            )
        return self.days[idx]

    def prev_bd_on_or_before(self, d: date) -> date:
        """Largest business day ``<= d``.  Raises if *d* precedes range."""
        idx = bisect.bisect_right(self.days, d)
        if idx == 0:
            raise IndexError(
                f"calendar '{self.name}' has no business day <= {d}"
            )
        return self.days[idx - 1]

    # -- range + walking -------------------------------------------------

    def business_days_in_range(self, start: date, end: date) -> list[date]:
        """All business days in ``[start, end]`` (inclusive both ends)."""
        if start > end:
            return []
        lo = bisect.bisect_left(self.days, start)
        hi = bisect.bisect_right(self.days, end)
        return list(self.days[lo:hi])

    def walk_backwards_bd(self, anchor: date, n: int) -> date:
        """Return the date that is *n* business days before (or on) *anchor*.

        ``n == 0`` returns the anchor snapped to a business day (prev_bd).
        ``n > 0`` walks further back.
        """
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        snapped = self.prev_bd_on_or_before(anchor)
        idx = bisect.bisect_right(self.days, snapped) - 1
        target = idx - n
        if target < 0:
            raise IndexError(
                f"calendar '{self.name}' has only {idx + 1} business days "
                f"on or before {anchor}; cannot walk {n} back"
            )
        return self.days[target]


# ---------------------------------------------------------------------------
# Period anchors (month-end, quarter-end, etc.)
# ---------------------------------------------------------------------------


def _last_weekday_of_month(year: int, month: int) -> date:
    """Calendar month-end snapped back to Mon-Fri (ignoring holidays)."""
    if month == 12:
        first_of_next = date(year + 1, 1, 1)
    else:
        first_of_next = date(year, month + 1, 1)
    d = first_of_next - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def _last_weekday_of_quarter(year: int, quarter: int) -> date:
    last_month = quarter * 3
    return _last_weekday_of_month(year, last_month)


def _last_weekday_of_year(year: int) -> date:
    return _last_weekday_of_month(year, 12)


def _last_weekday_of_week(d: date) -> date:
    """Friday of the ISO week containing *d*."""
    return d + timedelta(days=(4 - d.weekday()))


def _snap_to_prev_bd(calendar: BusinessDayCalendar, d: date) -> date:
    """Snap *d* to the previous business day on *calendar*; returns *d* if it is one."""
    if calendar.is_business_day(d):
        return d
    return calendar.prev_bd_on_or_before(d)


def expected_periods(
    freq: Frequency,
    start: date,
    end: date,
    calendar: BusinessDayCalendar,
) -> list[date]:
    """Canonical period-anchor dates for *freq* in ``[start, end]``.

    Each anchor is snapped to the previous business day on *calendar*
    when necessary.  Used by cache gap detection and by the resolver's
    observation-count lookback walk.
    """
    if start > end:
        return []

    if freq == "D":
        return calendar.business_days_in_range(start, end)

    if freq == "W":
        anchors: list[date] = []
        # Start at the first Friday on or after *start*
        cursor = start + timedelta(days=(4 - start.weekday()) % 7)
        while cursor <= end:
            anchors.append(_snap_to_prev_bd(calendar, cursor))
            cursor += timedelta(days=7)
        return [a for a in anchors if start <= a <= end]

    if freq == "M":
        anchors = []
        year, month = start.year, start.month
        while True:
            me = _last_weekday_of_month(year, month)
            if me > end:
                break
            if me >= start:
                anchors.append(_snap_to_prev_bd(calendar, me))
            if month == 12:
                year, month = year + 1, 1
            else:
                month += 1
        return anchors

    if freq == "Q":
        anchors = []
        quarter_months = (3, 6, 9, 12)
        year = start.year
        while True:
            for qm in quarter_months:
                qe = _last_weekday_of_month(year, qm)
                if qe > end:
                    return anchors
                if qe >= start:
                    anchors.append(_snap_to_prev_bd(calendar, qe))
            year += 1

    if freq == "A":
        anchors = []
        for year in range(start.year, end.year + 1):
            ye = _last_weekday_of_year(year)
            if start <= ye <= end:
                anchors.append(_snap_to_prev_bd(calendar, ye))
        return anchors

    raise ValueError(f"unsupported frequency: {freq!r}")


# ---------------------------------------------------------------------------
# Lookback walk: producer-grid-aware backward step
# ---------------------------------------------------------------------------


def walk_backwards(
    output_range: tuple[date, date],
    lookback: Lookback,
    producer_freq: Frequency,
    calendar: BusinessDayCalendar,
) -> tuple[date, date]:
    """Return the date range the producer must supply to satisfy *lookback*.

    The end of the returned range matches ``output_range[1]`` unchanged.
    The start is expanded backwards from ``output_range[0]`` by *lookback*,
    interpreted against *producer_freq* and *calendar*:

    - ``bd`` — ``n`` business days back on *calendar*.
    - ``obs`` — ``n`` period anchors back on *producer_freq*'s grid.
    - ``cal`` — ``n`` calendar days back (no snap).
    - ``months`` — ``n`` months back via ``relativedelta``, then snap
      to the previous producer-grid anchor so the producer sees a clean
      window ending at its own period boundary.
    """
    start, end = output_range
    n = lookback.n
    unit: LookbackUnit = lookback.unit

    if n == 0:
        return (start, end)

    if unit == "cal":
        return (start - timedelta(days=n), end)

    if unit == "bd":
        new_start = calendar.walk_backwards_bd(start, n)
        return (new_start, end)

    if unit == "months":
        raw = start - relativedelta(months=n)
        # Snap back to previous producer anchor so the producer returns
        # whole periods, not a partial first period.
        raw_window = expected_periods(producer_freq, raw, start, calendar)
        new_start = raw_window[0] if raw_window else raw
        return (new_start, end)

    if unit == "obs":
        # Walk *n* producer periods back from the start.  We generate anchors
        # going back until we have *n* strictly before *start*.
        probe = start
        span_days = 1
        collected: list[date] = []
        while len(collected) < n:
            probe_start = probe - timedelta(days=span_days)
            anchors = expected_periods(producer_freq, probe_start, start, calendar)
            # keep only strictly-before-start anchors
            collected = [a for a in anchors if a < start]
            if len(collected) >= n:
                new_start = collected[-n]
                return (new_start, end)
            span_days *= 2
            if span_days > _MAX_BACKWARD_CAL_DAYS:
                raise ValueError(
                    f"unable to walk {n} {producer_freq} observations back "
                    f"from {start} within {_MAX_BACKWARD_CAL_DAYS} calendar "
                    f"days on calendar '{calendar.name}'"
                )
        raise RuntimeError("unreachable")  # pragma: no cover

    raise ValueError(f"unknown lookback unit: {unit!r}")


# ---------------------------------------------------------------------------
# CalendarRegistry
# ---------------------------------------------------------------------------


class CalendarRegistry:
    """Process-wide cache of loaded :class:`BusinessDayCalendar` instances.

    Calendars are materialized lazily by name over a range chosen at load
    time (``load_range_start``..``load_range_end``).  Extending the range
    requires reloading; for typical backtests 20 years of range is enough.
    """

    def __init__(
        self,
        load_range_start: date,
        load_range_end: date,
    ) -> None:
        self._load_range_start = load_range_start
        self._load_range_end = load_range_end
        self._calendars: dict[str, BusinessDayCalendar] = {}

    async def load(self, session: AsyncSession, names: list[str]) -> None:
        """Load the named calendars from the DB.

        Idempotent: names already loaded are refreshed.  Names with no
        holidays in the table still get a Mon-Fri calendar over the
        configured range.
        """
        if not names:
            return
        stmt = select(CalendarHoliday.calendar_name, CalendarHoliday.holiday_date).where(
            CalendarHoliday.calendar_name.in_(names)
        )
        rows = (await session.execute(stmt)).all()
        per_name: dict[str, set[date]] = {n: set() for n in names}
        for cal_name, hol_date in rows:
            per_name.setdefault(cal_name, set()).add(hol_date)

        for name, holidays in per_name.items():
            self._calendars[name] = BusinessDayCalendar.from_holidays(
                name=name,
                holidays=holidays,
                start=self._load_range_start,
                end=self._load_range_end,
            )

    def register(self, calendar: BusinessDayCalendar) -> None:
        """Register a pre-built calendar (useful in tests)."""
        self._calendars[calendar.name] = calendar

    def get(self, name: str | None = None) -> BusinessDayCalendar:
        """Return a loaded calendar by name; falls back to :data:`DEFAULT_CALENDAR`."""
        key = name or DEFAULT_CALENDAR
        if key not in self._calendars:
            raise KeyError(
                f"calendar '{key}' not loaded; known: {sorted(self._calendars)}"
            )
        return self._calendars[key]

    def names(self) -> list[str]:
        return sorted(self._calendars)
