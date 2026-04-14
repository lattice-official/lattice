"""PostgreSQL-backed cache for computed time series data."""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from enum import Enum
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


class CacheStatus(Enum):
    """Result of range-based gap detection."""

    FULL_HIT = "full_hit"  # [start, end] ⊆ [cached_from, cached_to]
    PARTIAL = "partial"  # request extends beyond cached range
    FULL_MISS = "full_miss"  # no data cached for this series


@dataclass
class GapResult:
    """Directional gap detection result.

    ``gap_before`` and ``gap_after`` tell the execution engine exactly which
    portions of the requested range are missing, so it can compute only the
    gap (plus a lookback window) rather than the entire history.
    """

    status: CacheStatus
    cached_from: datetime.date | None
    cached_to: datetime.date | None
    gap_before: tuple[datetime.date, datetime.date] | None  # (start, end) of left gap
    gap_after: tuple[datetime.date, datetime.date] | None  # (start, end) of right gap


_UPSERT_SERIES_SQL = text("""
    INSERT INTO calc_series (calc_name, params_hash, params_json, calc_pack)
    VALUES (:calc_name, :params_hash, :params_json, :calc_pack)
    ON CONFLICT (calc_name, params_hash) DO NOTHING
    RETURNING id
""")

_SELECT_SERIES_SQL = text("""
    SELECT id FROM calc_series
    WHERE calc_name = :calc_name AND params_hash = :params_hash
""")

_SELECT_RANGE_SQL = text("""
    SELECT cached_from, cached_to FROM calc_series WHERE id = :series_id
""")

_SELECT_DATA_SQL = text("""
    SELECT date, value FROM calc_data
    WHERE series_id = :series_id AND date BETWEEN :start AND :end
    ORDER BY date
""")

_UPSERT_DATA_SQL = text("""
    INSERT INTO calc_data (series_id, date, value)
    VALUES (:series_id, :date, :value)
    ON CONFLICT (series_id, date) DO UPDATE SET value = EXCLUDED.value
""")

_UPDATE_RANGE_SQL = text("""
    UPDATE calc_series
    SET cached_from = COALESCE(LEAST(cached_from, :min_date), :min_date),
        cached_to   = COALESCE(GREATEST(cached_to, :max_date), :max_date),
        updated_at  = NOW()
    WHERE id = :series_id
""")

_SELECT_LATEST_FOR_SOURCE_SQL = text("""
    SELECT cd.date, cd.value
    FROM calc_data cd
    JOIN calc_series cs ON cs.id = cd.series_id
    WHERE cs.calc_name = :calc_name AND cs.params_hash = ''
    ORDER BY cd.date DESC
    LIMIT 1
""")

_SELECT_CORE_SERIES_SQL = text("""
    SELECT DISTINCT calc_name FROM calc_series
    WHERE calc_pack = '__core__'
    ORDER BY calc_name
""")


class CacheStore:
    """PostgreSQL-backed cache for computed time series."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def get_or_create_series(
        self,
        calc_name: str,
        params_hash: str,
        params: dict[str, Any],
        calc_pack: str,
    ) -> int:
        """Get or create a ``calc_series`` row.  Returns ``series_id``.

        Idempotent — calling with the same ``(calc_name, params_hash)``
        always returns the same id.
        """
        import json

        params_json = json.dumps(params, sort_keys=True)

        async with self._session_factory() as session:
            async with session.begin():
                result = await session.execute(
                    _UPSERT_SERIES_SQL,
                    {
                        "calc_name": calc_name,
                        "params_hash": params_hash,
                        "params_json": params_json,
                        "calc_pack": calc_pack,
                    },
                )
                row = result.fetchone()
                if row is not None:
                    return row[0]

                # Conflict — row already exists
                result = await session.execute(
                    _SELECT_SERIES_SQL,
                    {"calc_name": calc_name, "params_hash": params_hash},
                )
                return result.scalar_one()

    async def detect_gaps(
        self,
        series_id: int,
        start: datetime.date,
        end: datetime.date,
    ) -> GapResult:
        """Directional range-based gap detection.

        Compares ``[start, end]`` against the series' ``[cached_from, cached_to]``.
        No external calendar is consulted.
        """
        async with self._session_factory() as session:
            result = await session.execute(
                _SELECT_RANGE_SQL, {"series_id": series_id}
            )
            row = result.fetchone()

        if row is None:
            return GapResult(
                status=CacheStatus.FULL_MISS,
                cached_from=None,
                cached_to=None,
                gap_before=None,
                gap_after=None,
            )

        cached_from, cached_to = row[0], row[1]

        if cached_from is None:
            return GapResult(
                status=CacheStatus.FULL_MISS,
                cached_from=None,
                cached_to=None,
                gap_before=None,
                gap_after=None,
            )

        if start >= cached_from and end <= cached_to:
            return GapResult(
                status=CacheStatus.FULL_HIT,
                cached_from=cached_from,
                cached_to=cached_to,
                gap_before=None,
                gap_after=None,
            )

        gap_before = None
        gap_after = None
        one_day = datetime.timedelta(days=1)

        if start < cached_from:
            gap_before = (start, cached_from - one_day)
        if end > cached_to:
            gap_after = (cached_to + one_day, end)

        return GapResult(
            status=CacheStatus.PARTIAL,
            cached_from=cached_from,
            cached_to=cached_to,
            gap_before=gap_before,
            gap_after=gap_after,
        )

    async def read(
        self,
        series_id: int,
        start: datetime.date,
        end: datetime.date,
    ) -> pd.Series | None:
        """Read cached data for ``[start, end]``.

        Returns a ``pd.Series`` with ``DatetimeIndex``, or ``None`` if no
        data exists in the range.
        """
        async with self._session_factory() as session:
            result = await session.execute(
                _SELECT_DATA_SQL,
                {"series_id": series_id, "start": start, "end": end},
            )
            rows = result.fetchall()

        if not rows:
            return None

        dates = [r[0] for r in rows]
        values = [r[1] for r in rows]
        index = pd.DatetimeIndex(dates)
        return pd.Series(values, index=index, dtype=float)

    async def write(self, series_id: int, data: pd.Series) -> None:
        """Write computed data to cache.  Upserts on ``(series_id, date)``.

        Also updates ``cached_from`` / ``cached_to`` on ``calc_series``.
        """
        if data.empty:
            return

        records = [
            {
                "series_id": series_id,
                "date": idx.date() if isinstance(idx, datetime.datetime) else idx,
                "value": float(val),
            }
            for idx, val in data.items()
        ]

        min_date = min(r["date"] for r in records)
        max_date = max(r["date"] for r in records)

        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(_UPSERT_DATA_SQL, records)
                await session.execute(
                    _UPDATE_RANGE_SQL,
                    {
                        "series_id": series_id,
                        "min_date": min_date,
                        "max_date": max_date,
                    },
                )

    async def read_full_range(
        self, series_id: int
    ) -> tuple[datetime.date | None, datetime.date | None]:
        """Return ``(cached_from, cached_to)`` for a series."""
        async with self._session_factory() as session:
            result = await session.execute(
                _SELECT_RANGE_SQL, {"series_id": series_id}
            )
            row = result.fetchone()

        if row is None:
            return None, None
        return row[0], row[1]

    async def get_latest_for_source(
        self, calc_name: str
    ) -> tuple[datetime.date, float] | None:
        """Return ``(date, value)`` for the most recent data point of a core source.

        Only looks at series with ``params_hash = ''`` (core data convention).
        """
        async with self._session_factory() as session:
            result = await session.execute(
                _SELECT_LATEST_FOR_SOURCE_SQL, {"calc_name": calc_name}
            )
            row = result.fetchone()
        if row is None:
            return None
        return row[0], row[1]

    async def list_core_series(self) -> list[str]:
        """Return all ``calc_name`` values where ``calc_pack = '__core__'``."""
        async with self._session_factory() as session:
            result = await session.execute(_SELECT_CORE_SERIES_SQL)
            return [row[0] for row in result.fetchall()]

    async def write_batch(
        self, items: list[tuple[int, pd.Series]]
    ) -> None:
        """Write multiple series in a single transaction (all-or-nothing).

        Each item is ``(series_id, data)``.  Upserts data rows and updates
        ``cached_from`` / ``cached_to`` for every series touched.
        """
        if not items:
            return

        all_records: list[dict[str, Any]] = []
        range_updates: list[dict[str, Any]] = []

        for series_id, data in items:
            if data.empty:
                continue
            for idx, val in data.items():
                all_records.append({
                    "series_id": series_id,
                    "date": idx.date() if isinstance(idx, datetime.datetime) else idx,
                    "value": float(val),
                })
            dates = [
                r["date"] for r in all_records if r["series_id"] == series_id
            ]
            if dates:
                range_updates.append({
                    "series_id": series_id,
                    "min_date": min(dates),
                    "max_date": max(dates),
                })

        if not all_records:
            return

        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(_UPSERT_DATA_SQL, all_records)
                for update in range_updates:
                    await session.execute(_UPDATE_RANGE_SQL, update)
