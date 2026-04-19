"""Release calendar service: slot materialization, evaluator, and API support.

Two slot sources:

1. **Provider-supplied** — a core-data provider may implement
   ``release_schedule(source, start, end) -> list[ReleaseSlot]`` for
   high-fidelity data (e.g. an internal release tracker that knows the
   exact publication timestamp per observation period).

2. **Config-derived cadence** — for sources without a release-schedule
   method, operators declare a ``release_rule`` string in the core-data
   YAML entry (e.g. ``"15bd_after_period_end"``).  The service parses
   the rule into a :class:`ReleaseCadence` and materializes slots on
   demand.

The staleness evaluator reads ``source_release_schedule`` rows, compares
``now()`` against ``expected_release_ts + grace_period``, and emits a
structured ``release_late`` event for any row with no
``actual_release_ts``.  Deduplication via ``last_alerted_at`` prevents
repeated fires on every read.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from enum import Enum

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from lattice_engine.calendars import (
    BusinessDayCalendar,
    CalendarRegistry,
    DEFAULT_CALENDAR,
    expected_periods,
)
from lattice_engine.releases.models import SourceReleaseSchedule
from lattice_sdk.descriptors import Frequency


logger = logging.getLogger("lattice.releases")


class ReleaseStatus(str, Enum):
    """Row-level release status exposed through the API."""

    NOT_YET_DUE = "not_yet_due"
    ON_TIME = "on_time"
    LATE = "late"
    MISSING = "missing"  # Past expected + grace with no actual_release_ts.


@dataclass(frozen=True)
class ReleaseSlot:
    """A single (source, observation_period) release slot.

    The slot is the primary data unit a provider publishes or a config
    rule materializes.  ``grace_period_bd`` and ``actual_release_ts`` are
    typically ``None`` at materialization time; they are filled in later
    via ``POST /data/releases`` or by the staleness evaluator.
    """

    source: str
    observation_period: date
    expected_release_ts: datetime
    actual_release_ts: datetime | None = None
    grace_period_bd: int | None = None


@dataclass(frozen=True)
class ReleaseCadence:
    """Parsed ``release_rule`` — declarative publication cadence.

    - ``offset_bd`` — business days after the period end.
    - ``offset_cal`` — calendar days after the period end (mutually
      exclusive with ``offset_bd``).
    - ``release_time`` — wall-clock time-of-day of the release (UTC).
      Defaults to midnight when the rule doesn't specify.
    """

    offset_bd: int | None
    offset_cal: int | None
    release_time: time

    def apply(
        self, period_end: date, calendar: BusinessDayCalendar
    ) -> datetime:
        """Return the expected release timestamp for *period_end*."""
        if self.offset_bd is not None:
            # Walk *offset_bd* business days forward from period_end.
            anchor = period_end
            # Snap forward to a business day if period_end lands on a
            # weekend/holiday; the count starts from the first BD on or
            # after period_end.
            if not calendar.is_business_day(anchor):
                anchor = calendar.next_bd_on_or_after(anchor)
            import bisect
            idx = bisect.bisect_left(calendar.days, anchor)
            target_idx = idx + self.offset_bd
            if target_idx >= len(calendar.days):
                raise ValueError(
                    f"calendar '{calendar.name}' exhausted applying "
                    f"{self.offset_bd}bd offset from {period_end}"
                )
            release_date = calendar.days[target_idx]
        elif self.offset_cal is not None:
            release_date = period_end + timedelta(days=self.offset_cal)
        else:
            release_date = period_end
        return datetime.combine(
            release_date, self.release_time, tzinfo=timezone.utc
        )


_RELEASE_RULE_RE = re.compile(
    r"^\s*(?P<n>\d+)\s*(?P<unit>bd|cal)_after_period_end"
    r"(?:@(?P<time>\d{2}:\d{2}))?\s*$"
)


def parse_release_rule(rule: str) -> ReleaseCadence:
    """Parse a declarative release-rule string.

    Currently supported grammar::

        <N>bd_after_period_end[@HH:MM]      # N business days
        <N>cal_after_period_end[@HH:MM]     # N calendar days

    Examples:

    - ``"15bd_after_period_end"`` — 15 business days after period end,
      00:00 UTC.
    - ``"5cal_after_period_end@08:30"`` — 5 calendar days after period end
      at 08:30 UTC.
    """
    match = _RELEASE_RULE_RE.match(rule)
    if not match:
        raise ValueError(
            f"unsupported release_rule {rule!r}; expected "
            f"'<N>bd_after_period_end' or '<N>cal_after_period_end' "
            f"optionally followed by '@HH:MM'"
        )
    n = int(match.group("n"))
    unit = match.group("unit")
    time_str = match.group("time")
    release_time = (
        time.fromisoformat(time_str) if time_str is not None else time(0, 0)
    )
    if unit == "bd":
        return ReleaseCadence(
            offset_bd=n, offset_cal=None, release_time=release_time
        )
    return ReleaseCadence(
        offset_bd=None, offset_cal=n, release_time=release_time
    )


@dataclass(frozen=True)
class SourceReleaseConfig:
    """Per-source release-calendar configuration (from YAML)."""

    source_prefix: str
    frequency: Frequency
    cadence: ReleaseCadence | None
    grace_period_bd: int
    calendar_name: str


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class ReleaseCalendarService:
    """CRUD + evaluator for the release calendar.

    The service operates on ``SourceReleaseSchedule`` rows.  Materialization
    pulls slots either from a provider's ``release_schedule`` contract (if
    defined) or from config-derived cadence (``SourceReleaseConfig``).

    Expected-release resolution for any given source is idempotent: calling
    :meth:`materialize` repeatedly for the same range produces the same set
    of rows (via upsert on ``(source, observation_period)``).
    """

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        calendars: CalendarRegistry,
        source_configs: dict[str, SourceReleaseConfig] | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._calendars = calendars
        self._source_configs = source_configs or {}

    # ------------------------------------------------------------------
    # Materialization
    # ------------------------------------------------------------------

    def materialize_from_config(
        self,
        source: str,
        start: date,
        end: date,
    ) -> list[ReleaseSlot]:
        """Derive expected release slots for *source* from its config cadence.

        Returns an empty list when the source has no cadence configured.
        """
        cfg = self._resolve_config(source)
        if cfg is None or cfg.cadence is None:
            return []
        calendar = self._calendars.get(cfg.calendar_name)
        anchors = expected_periods(cfg.frequency, start, end, calendar)
        slots: list[ReleaseSlot] = []
        for anchor in anchors:
            expected = cfg.cadence.apply(anchor, calendar)
            slots.append(
                ReleaseSlot(
                    source=source,
                    observation_period=anchor,
                    expected_release_ts=expected,
                    grace_period_bd=cfg.grace_period_bd,
                )
            )
        return slots

    async def upsert_slots(self, slots: list[ReleaseSlot]) -> int:
        """Bulk upsert release slots.  Returns number of rows processed."""
        if not slots:
            return 0
        rows = [
            {
                "source": s.source,
                "observation_period": s.observation_period,
                "expected_release_ts": s.expected_release_ts,
                "actual_release_ts": s.actual_release_ts,
                "grace_period_bd": s.grace_period_bd,
            }
            for s in slots
        ]
        from sqlalchemy import func

        stmt = pg_insert(SourceReleaseSchedule).values(rows)
        stmt = stmt.on_conflict_do_update(
            index_elements=["source", "observation_period"],
            set_={
                "expected_release_ts": stmt.excluded.expected_release_ts,
                "grace_period_bd": stmt.excluded.grace_period_bd,
                # Preserve an existing actual_release_ts when the incoming
                # row has NULL; otherwise accept the new value.
                "actual_release_ts": func.coalesce(
                    stmt.excluded.actual_release_ts,
                    SourceReleaseSchedule.actual_release_ts,
                ),
            },
        )
        async with self._session_factory() as session:
            await session.execute(stmt)
            await session.commit()
        return len(slots)

    async def mark_actual(
        self,
        source: str,
        observation_period: date,
        actual_ts: datetime,
    ) -> bool:
        """Set ``actual_release_ts`` on a pending slot.

        Returns True when a row was updated, False when no matching slot
        exists.
        """
        async with self._session_factory() as session:
            stmt = select(SourceReleaseSchedule).where(
                SourceReleaseSchedule.source == source,
                SourceReleaseSchedule.observation_period == observation_period,
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is None:
                return False
            row.actual_release_ts = actual_ts
            await session.commit()
            return True

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    async def list_slots(
        self,
        source: str | None = None,
        from_date: date | None = None,
        to_date: date | None = None,
        status: ReleaseStatus | None = None,
        now: datetime | None = None,
    ) -> list[tuple[SourceReleaseSchedule, ReleaseStatus]]:
        """Return slots in range with computed status.

        ``now`` defaults to the current UTC time and is overridable for
        tests and deterministic evaluation.
        """
        now_utc = now or datetime.now(timezone.utc)
        stmt = select(SourceReleaseSchedule)
        if source is not None:
            stmt = stmt.where(SourceReleaseSchedule.source == source)
        if from_date is not None:
            stmt = stmt.where(
                SourceReleaseSchedule.observation_period >= from_date
            )
        if to_date is not None:
            stmt = stmt.where(
                SourceReleaseSchedule.observation_period <= to_date
            )
        stmt = stmt.order_by(
            SourceReleaseSchedule.source,
            SourceReleaseSchedule.expected_release_ts,
        )
        async with self._session_factory() as session:
            rows = (await session.execute(stmt)).scalars().all()

        out: list[tuple[SourceReleaseSchedule, ReleaseStatus]] = []
        for row in rows:
            row_status = self._status_for(row, now_utc)
            if status is not None and row_status is not status:
                continue
            out.append((row, row_status))
        return out

    # ------------------------------------------------------------------
    # Staleness evaluator
    # ------------------------------------------------------------------

    async def evaluate(
        self,
        source: str | None = None,
        now: datetime | None = None,
    ) -> list[dict]:
        """Emit ``release_late`` events for slots past ``expected + grace``.

        Updates ``last_alerted_at`` to dedupe repeated fires.  Returns the
        list of event dicts that were emitted so callers can log or
        forward them.
        """
        now_utc = now or datetime.now(timezone.utc)
        slots = await self.list_slots(source=source, now=now_utc)
        events: list[dict] = []
        async with self._session_factory() as session:
            for row, row_status in slots:
                if row_status not in (ReleaseStatus.LATE, ReleaseStatus.MISSING):
                    continue
                if row.last_alerted_at is not None and (
                    now_utc - row.last_alerted_at
                ) < timedelta(hours=1):
                    # Already alerted recently.
                    continue
                event = {
                    "source": row.source,
                    "observation_period": row.observation_period.isoformat(),
                    "expected_release_ts": row.expected_release_ts.isoformat(),
                    "days_late": self._days_late(row, now_utc),
                    "status": row_status.value,
                }
                events.append(event)
                logger.warning("release_late %s", event)
                # Fetch-and-update so last_alerted_at persists across
                # sessions.
                persisted = await session.get(SourceReleaseSchedule, row.id)
                if persisted is not None:
                    persisted.last_alerted_at = now_utc
            if events:
                await session.commit()
        return events

    # ------------------------------------------------------------------
    # Status + dates (module-visible for tests)
    # ------------------------------------------------------------------

    def _status_for(
        self, row: SourceReleaseSchedule, now: datetime
    ) -> ReleaseStatus:
        cfg = self._resolve_config(row.source)
        grace_bd = row.grace_period_bd
        if grace_bd is None:
            grace_bd = cfg.grace_period_bd if cfg is not None else 0
        grace_td = _grace_timedelta(
            grace_bd,
            self._calendars.get(cfg.calendar_name if cfg else None),
            row.expected_release_ts.date(),
        )
        deadline = row.expected_release_ts + grace_td
        if row.actual_release_ts is not None:
            return (
                ReleaseStatus.ON_TIME
                if row.actual_release_ts <= deadline
                else ReleaseStatus.LATE
            )
        if now <= row.expected_release_ts:
            return ReleaseStatus.NOT_YET_DUE
        if now <= deadline:
            return ReleaseStatus.LATE
        return ReleaseStatus.MISSING

    def _days_late(
        self, row: SourceReleaseSchedule, now: datetime
    ) -> float:
        delta = now - row.expected_release_ts
        return round(delta.total_seconds() / 86400, 2)

    def _resolve_config(self, source: str) -> SourceReleaseConfig | None:
        """Find the SourceReleaseConfig for a fully-qualified source string."""
        prefix = source.partition(":")[0]
        return self._source_configs.get(prefix)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _grace_timedelta(
    grace_bd: int,
    calendar: BusinessDayCalendar,
    anchor: date,
) -> timedelta:
    """Convert ``grace_bd`` business days into a ``timedelta``.

    Grace is measured from ``expected_release_ts`` forward by N business
    days on *calendar*.  We convert the business-day span into a calendar-
    day delta so the caller can add it to a ``datetime``.
    """
    if grace_bd <= 0:
        return timedelta(0)
    # Walk forward from the expected release anchor by grace_bd business
    # days and return the calendar-day difference.
    import bisect
    snapped = (
        anchor
        if calendar.is_business_day(anchor)
        else calendar.next_bd_on_or_after(anchor)
    )
    idx = bisect.bisect_left(calendar.days, snapped)
    target_idx = idx + grace_bd
    if target_idx >= len(calendar.days):
        # Fall back to ceil(grace_bd * 7 / 5) calendar days — conservative
        # upper bound that avoids a calendar-exhaustion error deep inside
        # the evaluator.
        return timedelta(days=int(grace_bd * 7 / 5) + 1)
    target_date = calendar.days[target_idx]
    return timedelta(days=(target_date - anchor).days)
