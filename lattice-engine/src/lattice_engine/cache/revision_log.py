"""Thin DAO over ``source_revision_log`` and ``series_revision_checkpoint``.

Used by the L4b staleness pre-pass to answer two questions:

1. "What obs_dates have been revised for source S since this series last
   checked?" — ``revisions_since``.
2. "Advance this series' checkpoint past these events so we don't see them
   again on the next read." — ``advance_checkpoint``.

The pre-pass combines revisions_since output with ``calc_data_vintage.min_obs``
/ ``max_obs`` lookback-overlap to flag stale calc dates.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


_SELECT_REVISIONS_SINCE_SQL = text("""
    SELECT obs_date, knowledge_date, event_ts
    FROM source_revision_log
    WHERE source = :source
      AND (:last_event_ts IS NULL OR event_ts > :last_event_ts)
    ORDER BY event_ts
""")

_SELECT_LATEST_EVENT_TS_SQL = text("""
    SELECT MAX(event_ts) FROM source_revision_log WHERE source = :source
""")

_UPSERT_CHECKPOINT_SQL = text("""
    INSERT INTO series_revision_checkpoint (series_id, source, last_event_ts)
    VALUES (:series_id, :source, :last_event_ts)
    ON CONFLICT (series_id, source)
    DO UPDATE SET last_event_ts = GREATEST(
        series_revision_checkpoint.last_event_ts,
        EXCLUDED.last_event_ts
    )
""")

_SELECT_CHECKPOINT_SQL = text("""
    SELECT last_event_ts FROM series_revision_checkpoint
    WHERE series_id = :series_id AND source = :source
""")


@dataclass
class RevisionEvent:
    """One row from ``source_revision_log``."""

    obs_date: datetime.date
    knowledge_date: datetime.date
    event_ts: datetime.datetime


class RevisionLog:
    """DAO for ``source_revision_log`` + per-series checkpoints."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def get_checkpoint(
        self, series_id: int, source: str
    ) -> datetime.datetime | None:
        """Return the last-reconciled ``event_ts`` for this (series, source).

        ``None`` means the series has never been reconciled for this source —
        all events count as "new" on the next staleness check.
        """
        async with self._session_factory() as session:
            result = await session.execute(
                _SELECT_CHECKPOINT_SQL,
                {"series_id": series_id, "source": source},
            )
            row = result.fetchone()
        return row[0] if row is not None else None

    async def revisions_since(
        self, source: str, last_event_ts: datetime.datetime | None
    ) -> list[RevisionEvent]:
        """Return all revision events for *source* strictly after *last_event_ts*.

        If *last_event_ts* is ``None`` (no checkpoint yet), returns every
        recorded event for the source.
        """
        async with self._session_factory() as session:
            result = await session.execute(
                _SELECT_REVISIONS_SINCE_SQL,
                {"source": source, "last_event_ts": last_event_ts},
            )
            rows = result.fetchall()
        return [RevisionEvent(obs_date=r[0], knowledge_date=r[1], event_ts=r[2]) for r in rows]

    async def latest_event_ts(self, source: str) -> datetime.datetime | None:
        """Return the max event_ts for *source*, or ``None`` if no events exist."""
        async with self._session_factory() as session:
            result = await session.execute(
                _SELECT_LATEST_EVENT_TS_SQL, {"source": source}
            )
            row = result.fetchone()
        return row[0] if row is not None else None

    async def advance_checkpoint(
        self,
        series_id: int,
        source: str,
        last_event_ts: datetime.datetime,
    ) -> None:
        """Upsert the checkpoint for this (series, source) pair.

        Uses ``GREATEST`` to guarantee monotonic advancement: concurrent
        readers never move the checkpoint backward.
        """
        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(
                    _UPSERT_CHECKPOINT_SQL,
                    {
                        "series_id": series_id,
                        "source": source,
                        "last_event_ts": last_event_ts,
                    },
                )
