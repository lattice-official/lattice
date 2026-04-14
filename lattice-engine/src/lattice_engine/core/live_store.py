"""In-memory store for transient live data points with TTL expiration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone


@dataclass
class LiveDataPoint:
    """A single live-injected data point."""

    value: float
    injected_at: datetime
    date: date


class LiveDataStore:
    """In-memory store for live data points.  Not persisted across restarts.

    Live data is ephemeral by design — feed handlers re-inject on
    reconnection.  Points expire after ``default_ttl``.

    Thread-safety: all public methods are synchronous and non-yielding,
    so they are safe under asyncio's single-threaded event loop (no
    interleaving possible between ``await`` points).  If access from
    multiple OS threads is ever needed, external locking must be added.
    """

    def __init__(self, default_ttl: timedelta = timedelta(hours=2)) -> None:
        self._data: dict[str, LiveDataPoint] = {}  # "source:date_iso" -> point
        self._latest: dict[str, str] = {}  # source -> latest key
        self._default_ttl = default_ttl

    @property
    def default_ttl(self) -> timedelta:
        """The TTL applied to live data points."""
        return self._default_ttl

    def set(self, source: str, dt: date, value: float) -> None:
        """Store (or overwrite) a live data point."""
        key = self._key(source, dt)
        self._data[key] = LiveDataPoint(
            value=value,
            injected_at=datetime.now(timezone.utc),
            date=dt,
        )
        self._latest[source] = key

    def get(self, source: str, dt: date) -> LiveDataPoint | None:
        """Return a live point if it exists and hasn't expired."""
        key = self._key(source, dt)
        point = self._data.get(key)
        if point is None:
            return None
        if self._is_expired(point):
            self._remove(key, source)
            return None
        return point

    def get_status(self, source: str) -> LiveDataPoint | None:
        """Return the latest live point for *source*, or ``None``."""
        key = self._latest.get(source)
        if key is None:
            return None
        point = self._data.get(key)
        if point is None:
            del self._latest[source]
            return None
        if self._is_expired(point):
            self._remove(key, source)
            return None
        return point

    def get_all_sources(self) -> list[str]:
        """Return all sources that have unexpired live data."""
        expired: list[str] = []
        for source, key in self._latest.items():
            point = self._data.get(key)
            if point is None or self._is_expired(point):
                expired.append(source)
        for source in expired:
            key = self._latest.pop(source, None)
            if key is not None:
                self._data.pop(key, None)
        return sorted(self._latest)

    def clear_for_source(self, source: str, dt: date) -> None:
        """Remove the live point for *source* + *date* (EOD cutover)."""
        key = self._key(source, dt)
        self._remove(key, source)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _key(source: str, dt: date) -> str:
        return f"{source}:{dt.isoformat()}"

    def _is_expired(self, point: LiveDataPoint) -> bool:
        age = datetime.now(timezone.utc) - point.injected_at
        return age > self._default_ttl

    def _remove(self, key: str, source: str) -> None:
        self._data.pop(key, None)
        if self._latest.get(source) == key:
            del self._latest[source]
