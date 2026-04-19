"""PostgreSQL-backed cache for computed time series data."""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from enum import Enum
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from lattice_engine.calendars import BusinessDayCalendar, expected_periods
from lattice_sdk.descriptors import Frequency


class CacheStatus(Enum):
    """Result of range-based gap detection."""

    FULL_HIT = "full_hit"  # [start, end] ⊆ [cached_from, cached_to]
    PARTIAL = "partial"  # request extends beyond cached range
    FULL_MISS = "full_miss"  # no data cached for this series


class FrequencyMismatchError(Exception):
    """Raised when a caller tries to re-key a ``calc_series`` row to a new frequency.

    Frequency is immutable once set on a ``series_id``.  Authors who need
    to change a calc's output frequency must publish under a new
    ``calc_name`` (and delete the old series row if the old history is
    no longer wanted).
    """

    def __init__(self, calc_name: str, existing: str, requested: str) -> None:
        self.calc_name = calc_name
        self.existing = existing
        self.requested = requested
        super().__init__(
            f"calc_series '{calc_name}' already exists with frequency "
            f"'{existing}', cannot re-key to '{requested}'. Frequency is "
            f"immutable — publish under a new calc_name or delete the "
            f"existing series first."
        )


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
    INSERT INTO calc_series (calc_name, params_hash, params_json, calc_pack, as_of, frequency)
    VALUES (:calc_name, :params_hash, :params_json, :calc_pack, :as_of, :frequency)
    ON CONFLICT DO NOTHING
    RETURNING id
""")

_SELECT_SERIES_WITH_FREQ_SQL = text("""
    SELECT id, frequency FROM calc_series
    WHERE calc_name = :calc_name
      AND params_hash = :params_hash
      AND as_of IS NOT DISTINCT FROM :as_of
""")

_SELECT_SERIES_SQL = text("""
    SELECT id FROM calc_series
    WHERE calc_name = :calc_name
      AND params_hash = :params_hash
      AND as_of IS NOT DISTINCT FROM :as_of
""")

_SELECT_RANGE_SQL = text("""
    SELECT cached_from, cached_to, frequency FROM calc_series WHERE id = :series_id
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

# --- Vintage & cache-management extensions (Step 16) --------------------

_UPSERT_VINTAGE_SQL = text("""
    INSERT INTO calc_data_vintage
        (series_id, date, source, knowledge_date, min_obs, max_obs)
    VALUES (:series_id, :date, :source, :knowledge_date, :min_obs, :max_obs)
    ON CONFLICT (series_id, date, source) DO UPDATE
        SET knowledge_date = EXCLUDED.knowledge_date,
            min_obs        = EXCLUDED.min_obs,
            max_obs        = EXCLUDED.max_obs
""")

_SELECT_VINTAGES_SQL = text("""
    SELECT date, source, knowledge_date, min_obs, max_obs
    FROM calc_data_vintage
    WHERE series_id = :series_id AND date BETWEEN :start AND :end
    ORDER BY date, source
""")

_DELETE_RANGE_SQL = text("""
    DELETE FROM calc_data
    WHERE series_id = :series_id AND date BETWEEN :start AND :end
""")

_DELETE_VINTAGE_RANGE_SQL = text("""
    DELETE FROM calc_data_vintage
    WHERE series_id = :series_id AND date BETWEEN :start AND :end
""")

_DELETE_ALL_DATA_SQL = text("""
    DELETE FROM calc_data WHERE series_id = :series_id
""")

_DELETE_ALL_VINTAGE_SQL = text("""
    DELETE FROM calc_data_vintage WHERE series_id = :series_id
""")

_RESET_SERIES_RANGE_SQL = text("""
    UPDATE calc_series
    SET cached_from = NULL, cached_to = NULL, updated_at = NOW()
    WHERE id = :series_id
""")

# After a partial delete, recompute the cached_from/cached_to from what's left.
_RECOMPUTE_SERIES_RANGE_SQL = text("""
    UPDATE calc_series
    SET cached_from = sub.min_d,
        cached_to   = sub.max_d,
        updated_at  = NOW()
    FROM (
        SELECT MIN(date) AS min_d, MAX(date) AS max_d
        FROM calc_data WHERE series_id = :series_id
    ) AS sub
    WHERE calc_series.id = :series_id
""")

_GET_STATUS_SQL = text("""
    SELECT
        cs.id,
        cs.cached_from,
        cs.cached_to,
        cs.updated_at,
        cs.calc_pack,
        cs.params_json,
        (SELECT COUNT(*) FROM calc_data cd WHERE cd.series_id = cs.id) AS data_points
    FROM calc_series cs
    WHERE cs.calc_name = :calc_name
      AND cs.params_hash = :params_hash
      AND cs.as_of IS NOT DISTINCT FROM :as_of
""")

# core_data_vintage writes (BuiltinVintageProvider store of truth).
_UPSERT_CORE_VINTAGE_SQL = text("""
    INSERT INTO core_data_vintage
        (source, observation_date, knowledge_date, value)
    VALUES (:source, :obs, :kd, :value)
    ON CONFLICT (source, observation_date, knowledge_date) DO UPDATE
        SET value = EXCLUDED.value
""")

_LATEST_KD_FOR_OBS_SQL = text("""
    SELECT MAX(knowledge_date) FROM core_data_vintage
    WHERE source = :source AND observation_date = :obs
""")

# L4b staleness query: find calc dates where a recently-revised observation
# for one of the upstream sources falls within the calc's effective
# consumption window.
#
# The upper bound is ``cdv.date`` (the calc output date), NOT ``cdv.max_obs``.
# Rationale: ``max_obs`` records the freshest obs consumed at compute time,
# but under ``ffill`` alignment a new obs arriving between ``max_obs`` and
# ``cdv.date`` would now feed into the calc. Using ``cdv.date`` catches that
# tail case. ``min_obs`` still bounds the lower end to avoid flagging
# calc dates whose lookback window never covered the revised obs.
_FIND_STALE_DATES_L4B_SQL = text("""
    SELECT DISTINCT cdv.date
    FROM calc_data_vintage cdv
    JOIN source_revision_log srl
      ON cdv.source = srl.source
     AND srl.obs_date BETWEEN cdv.min_obs AND cdv.date
    LEFT JOIN series_revision_checkpoint ckpt
      ON ckpt.series_id = cdv.series_id AND ckpt.source = cdv.source
    WHERE cdv.series_id = :series_id
      AND cdv.date BETWEEN :start AND :end
      AND (ckpt.last_event_ts IS NULL OR srl.event_ts > ckpt.last_event_ts)
    ORDER BY cdv.date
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
        as_of: datetime.date | None = None,
        frequency: str = "D",
    ) -> int:
        """Get or create a ``calc_series`` row.  Returns ``series_id``.

        Idempotent — calling with the same
        ``(calc_name, params_hash, as_of)`` always returns the same id.

        ``as_of = None`` → latest-tracking series (subject to refresh).
        ``as_of = <date>`` → point-in-time snapshot (immutable).

        On re-key, the caller's ``frequency`` must match the row's existing
        frequency; :class:`FrequencyMismatchError` is raised otherwise.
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
                        "as_of": as_of,
                        "frequency": frequency,
                    },
                )
                row = result.fetchone()
                if row is not None:
                    return row[0]

                # Conflict — row already exists.  Fetch it and verify frequency.
                result = await session.execute(
                    _SELECT_SERIES_WITH_FREQ_SQL,
                    {
                        "calc_name": calc_name,
                        "params_hash": params_hash,
                        "as_of": as_of,
                    },
                )
                existing_id, existing_freq = result.one()
                if existing_freq != frequency:
                    raise FrequencyMismatchError(
                        calc_name=calc_name,
                        existing=existing_freq,
                        requested=frequency,
                    )
                return existing_id

    async def get_series_id(
        self,
        calc_name: str,
        params_hash: str,
        as_of: datetime.date | None = None,
    ) -> int | None:
        """Return an existing ``series_id`` or ``None`` if not yet created.

        Non-creating counterpart to :meth:`get_or_create_series`. Used by
        ``/cache/status`` and ``/cache/invalidate`` where creating a
        series on lookup would be wrong.
        """
        async with self._session_factory() as session:
            result = await session.execute(
                _SELECT_SERIES_SQL,
                {
                    "calc_name": calc_name,
                    "params_hash": params_hash,
                    "as_of": as_of,
                },
            )
            row = result.fetchone()
        return row[0] if row is not None else None

    async def detect_gaps(
        self,
        series_id: int,
        start: datetime.date,
        end: datetime.date,
        *,
        calendar: BusinessDayCalendar | None = None,
    ) -> GapResult:
        """Directional range-based gap detection.

        When the series' frequency is non-daily and a *calendar* is
        supplied, the request bounds are first snapped to the series'
        period anchors (month-ends for ``M``, etc.) before comparison.
        A daily series or a missing calendar falls back to raw
        ``[start, end]`` bounds — identical to pre-Step-18 behaviour.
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

        cached_from, cached_to, frequency = row[0], row[1], row[2]

        # Snap the request window to period anchors for non-daily series.
        probe_start, probe_end = self._probe_bounds(
            start, end, frequency, calendar,
        )

        if cached_from is None:
            return GapResult(
                status=CacheStatus.FULL_MISS,
                cached_from=None,
                cached_to=None,
                gap_before=None,
                gap_after=None,
            )

        if probe_start >= cached_from and probe_end <= cached_to:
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

        if probe_start < cached_from:
            gap_before = (probe_start, cached_from - one_day)
        if probe_end > cached_to:
            gap_after = (cached_to + one_day, probe_end)

        return GapResult(
            status=CacheStatus.PARTIAL,
            cached_from=cached_from,
            cached_to=cached_to,
            gap_before=gap_before,
            gap_after=gap_after,
        )

    @staticmethod
    def _probe_bounds(
        start: datetime.date,
        end: datetime.date,
        frequency: str,
        calendar: BusinessDayCalendar | None,
    ) -> tuple[datetime.date, datetime.date]:
        """Snap ``[start, end]`` to the first/last period anchor for *frequency*.

        Daily series (or requests with no calendar) pass through unchanged.
        For non-daily series the probe range tightens to the anchors that
        fall inside the requested window — so a request that spans a
        whole month against an ``M`` series is treated as a single
        (month-end, month-end) point rather than a calendar-day range.
        """
        if frequency == "D" or calendar is None:
            return start, end
        try:
            freq_typed: Frequency = frequency  # type: ignore[assignment]
            anchors = expected_periods(freq_typed, start, end, calendar)
        except (ValueError, KeyError):
            return start, end
        if not anchors:
            return start, end
        return anchors[0], anchors[-1]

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

    # ------------------------------------------------------------------
    # Vintage-aware writes & reads (Step 16 L4b)
    # ------------------------------------------------------------------

    async def write_vintage_entries(
        self,
        series_id: int,
        entries: list[dict[str, Any]],
    ) -> None:
        """Upsert per-(calc_date, source) vintage rows into ``calc_data_vintage``.

        Each entry is a dict with keys ``date``, ``source``,
        ``knowledge_date``, ``min_obs``, ``max_obs``. Used both for core
        data rows (``source == calc_name``, ``min_obs == max_obs == date``)
        and for calc outputs (``source`` = leaf core source, ``min_obs``
        / ``max_obs`` = the obs-range consumed from that source for that
        calc date).
        """
        if not entries:
            return
        records = [{"series_id": series_id, **e} for e in entries]
        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(_UPSERT_VINTAGE_SQL, records)

    async def read_vintages(
        self,
        series_id: int,
        start: datetime.date,
        end: datetime.date,
    ) -> list[dict[str, Any]]:
        """Read ``calc_data_vintage`` rows for ``[start, end]``.

        Returns a list of ``{date, source, knowledge_date, min_obs, max_obs}``.
        """
        async with self._session_factory() as session:
            result = await session.execute(
                _SELECT_VINTAGES_SQL,
                {"series_id": series_id, "start": start, "end": end},
            )
            rows = result.fetchall()
        return [
            {
                "date": r[0],
                "source": r[1],
                "knowledge_date": r[2],
                "min_obs": r[3],
                "max_obs": r[4],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Targeted invalidation (Step 15 folded in)
    # ------------------------------------------------------------------

    async def delete_range(
        self,
        series_id: int,
        start: datetime.date,
        end: datetime.date,
    ) -> int:
        """Delete cached rows in ``[start, end]``; return the count deleted.

        Also deletes vintage side-table rows in the same range, and
        recomputes ``cached_from`` / ``cached_to`` from what remains.
        """
        async with self._session_factory() as session:
            async with session.begin():
                result = await session.execute(
                    _DELETE_RANGE_SQL,
                    {"series_id": series_id, "start": start, "end": end},
                )
                deleted = result.rowcount or 0
                await session.execute(
                    _DELETE_VINTAGE_RANGE_SQL,
                    {"series_id": series_id, "start": start, "end": end},
                )
                await session.execute(
                    _RECOMPUTE_SERIES_RANGE_SQL,
                    {"series_id": series_id},
                )
        return deleted

    async def delete_all(self, series_id: int) -> int:
        """Delete every cached row for *series_id*; reset ``cached_from/to``.

        Returns the count deleted from ``calc_data``.
        """
        async with self._session_factory() as session:
            async with session.begin():
                result = await session.execute(
                    _DELETE_ALL_DATA_SQL, {"series_id": series_id}
                )
                deleted = result.rowcount or 0
                await session.execute(
                    _DELETE_ALL_VINTAGE_SQL, {"series_id": series_id}
                )
                await session.execute(
                    _RESET_SERIES_RANGE_SQL, {"series_id": series_id}
                )
        return deleted

    # ------------------------------------------------------------------
    # Status / observability (Step 15 folded in)
    # ------------------------------------------------------------------

    async def get_status(
        self,
        calc_name: str,
        params_hash: str,
        as_of: datetime.date | None = None,
    ) -> dict[str, Any] | None:
        """Return coverage info for a (calc_name, params_hash, as_of) series.

        ``None`` when the series has never been created.
        """
        async with self._session_factory() as session:
            result = await session.execute(
                _GET_STATUS_SQL,
                {
                    "calc_name": calc_name,
                    "params_hash": params_hash,
                    "as_of": as_of,
                },
            )
            row = result.fetchone()
        if row is None:
            return None
        return {
            "series_id": row[0],
            "cached_from": row[1],
            "cached_to": row[2],
            "last_updated": row[3],
            "calc_pack": row[4],
            "params_json": row[5],
            "data_points": row[6],
        }

    # ------------------------------------------------------------------
    # L4b staleness detection
    # ------------------------------------------------------------------

    async def write_core_vintage(
        self,
        source: str,
        obs: datetime.date,
        kd: datetime.date,
        value: float,
    ) -> None:
        """Append or replace a ``core_data_vintage`` row.

        The vintage store is a composite PK on
        ``(source, observation_date, knowledge_date)``, so identical
        re-inserts upsert the value. Different ``knowledge_date`` for the
        same obs appends a new vintage — this is the whole point.
        """
        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(_UPSERT_CORE_VINTAGE_SQL, {
                    "source": source, "obs": obs, "kd": kd, "value": value,
                })

    async def get_max_known_kd(
        self, source: str, obs: datetime.date
    ) -> datetime.date | None:
        """Return the max stored ``knowledge_date`` for ``(source, obs)``.

        ``None`` if no row exists yet in ``core_data_vintage``.
        """
        async with self._session_factory() as session:
            result = await session.execute(
                _LATEST_KD_FOR_OBS_SQL, {"source": source, "obs": obs}
            )
            return result.scalar()

    async def find_stale_dates_l4b(
        self,
        series_id: int,
        start: datetime.date,
        end: datetime.date,
    ) -> list[datetime.date]:
        """Return calc dates in ``[start, end]`` that have been invalidated by
        new revisions since this series last checkpointed.

        A calc date ``D`` is "stale" iff at least one source's revision log
        has an event newer than the series' checkpoint whose ``obs_date``
        falls in ``[min_obs, D]`` for the same source.

        The upper bound is the calc date itself (not ``max_obs``) so the
        check also catches new observations arriving after the previously-
        consumed window — e.g. March CPI appearing with kd > obs, which
        under ``ffill`` alignment would feed into calc dates >= 3/31 even
        though the 9am compute saw only Feb data.

        Returns an empty list if no revisions apply — the common fast path.
        """
        async with self._session_factory() as session:
            result = await session.execute(
                _FIND_STALE_DATES_L4B_SQL,
                {"series_id": series_id, "start": start, "end": end},
            )
            return [row[0] for row in result.fetchall()]
