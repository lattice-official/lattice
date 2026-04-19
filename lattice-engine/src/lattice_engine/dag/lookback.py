"""Lookback propagation primitives for the DAG resolver.

The resolver uses :func:`resolve_window` to compute, for each node, the
date range its producer(s) must supply.  The result is calendar-aware:
the walk happens on the producer's frequency grid (daily, monthly,
quarterly, etc.) over a named business-day calendar.

Call sites that previously used the buffer heuristic
(``estimate_calendar_days_for_lookback``) should now call
:func:`resolve_window` or, when they only need a single anchor walked
backwards, :func:`expand_backwards`.
"""

from __future__ import annotations

from datetime import date

from lattice_sdk.descriptors import Frequency, Lookback

from lattice_engine.calendars import BusinessDayCalendar, walk_backwards


def resolve_window(
    output_range: tuple[date, date],
    lookback: Lookback,
    producer_freq: Frequency,
    calendar: BusinessDayCalendar,
) -> tuple[date, date]:
    """Return the date range the producer must supply for *output_range*.

    Delegates to :func:`lattice_engine.calendars.walk_backwards`; the
    returned range shares the same end date as *output_range*.
    """
    return walk_backwards(output_range, lookback, producer_freq, calendar)


def expand_backwards(
    anchor: date,
    lookback: Lookback,
    producer_freq: Frequency,
    calendar: BusinessDayCalendar,
) -> date:
    """Walk *anchor* backwards by *lookback* on *calendar*.

    Convenience for call sites that only care about the start date
    (e.g. ``compute_start = output_start - lookback`` semantics).
    """
    start, _ = walk_backwards(
        (anchor, anchor), lookback, producer_freq, calendar,
    )
    return start


def widen_range(
    existing: tuple[date, date],
    new: tuple[date, date],
) -> tuple[date, date]:
    """Return the widest range that covers both *existing* and *new*."""
    return (min(existing[0], new[0]), max(existing[1], new[1]))
