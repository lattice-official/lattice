"""Lookback heuristics and date-range utilities for the DAG resolver."""

from __future__ import annotations

import math
from datetime import date


def estimate_calendar_days_for_lookback(
    n: int,
    buffer: float = 1.6,
) -> int:
    """Convert *n* business-day lookback to calendar days with a safety buffer.

    The weekday-only ratio is 7/5 ≈ 1.4.  The default *buffer* of 1.6
    provides ~14 % margin on top of that for holidays.

    Returns 0 when *n* ≤ 0 (no lookback needed).
    """
    if n <= 0:
        return 0
    return math.ceil(n * buffer)


def widen_range(
    existing: tuple[date, date],
    new: tuple[date, date],
) -> tuple[date, date]:
    """Return the widest range that covers both *existing* and *new*."""
    return (min(existing[0], new[0]), max(existing[1], new[1]))
