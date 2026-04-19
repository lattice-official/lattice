"""Per-source revision watermark store.

A *watermark* for a source is the maximum ``knowledge_date`` ever seen for a
row where ``knowledge_date > observation_date`` — i.e. a revision or a
late-arriving publication. Routine same-day appends (``kd == obs``) never
advance the watermark. This prevents daily market-data tick-ups from
invalidating historical caches while preserving full staleness detection for
genuinely revising econ series.

The store is an in-memory dict backed by the ``source_watermark`` table.
Loaded once at startup, updated write-through on every revision event.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


_LOAD_ALL_SQL = text("SELECT source, watermark FROM source_watermark")

_UPSERT_WATERMARK_SQL = text("""
    INSERT INTO source_watermark (source, watermark, updated_at)
    VALUES (:source, :watermark, NOW())
    ON CONFLICT (source)
    DO UPDATE SET watermark  = GREATEST(source_watermark.watermark, EXCLUDED.watermark),
                  updated_at = NOW()
    RETURNING watermark
""")

_INSERT_REVISION_LOG_SQL = text("""
    INSERT INTO source_revision_log (source, obs_date, knowledge_date)
    VALUES (:source, :obs_date, :knowledge_date)
""")


@dataclass
class VintageEventResult:
    """Outcome of ``record_vintage_event``."""

    is_revision: bool              # True iff kd > obs (logged + watermark considered)
    watermark_advanced: bool       # True iff this event advanced the in-memory watermark
    new_watermark: datetime.date | None


class WatermarkStore:
    """In-memory cache of ``source -> watermark`` backed by the DB."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory
        self._watermarks: dict[str, datetime.date] = {}
        self._loaded = False

    async def load(self) -> None:
        """Populate the in-memory dict from the DB. Call once at app startup."""
        async with self._session_factory() as session:
            result = await session.execute(_LOAD_ALL_SQL)
            rows = result.fetchall()
        self._watermarks = {row[0]: row[1] for row in rows}
        self._loaded = True

    def get(self, source: str) -> datetime.date | None:
        """Return the current watermark for *source*, or ``None`` if unknown.

        An unknown source means: no revision has ever been observed for it.
        Staleness checks treat this as "no work to do" — correct for pure
        append-only sources like market data.
        """
        return self._watermarks.get(source)

    def get_max_watermark(self, sources: list[str]) -> datetime.date | None:
        """Return the max watermark across several sources.

        Sources with no watermark are skipped. Returns ``None`` if no source
        in the list has any watermark.
        """
        dates = [self._watermarks[s] for s in sources if s in self._watermarks]
        return max(dates) if dates else None

    async def record_vintage_event(
        self,
        source: str,
        obs_date: datetime.date,
        knowledge_date: datetime.date,
    ) -> VintageEventResult:
        """Record a (source, obs, kd) fact and return what happened.

        Behavior:
        * ``kd <= obs`` -> routine append. No log entry, no watermark change.
        * ``kd > obs``  -> revision / late publication.
            - Append to ``source_revision_log``.
            - Upsert ``source_watermark`` with ``GREATEST(existing, kd)``.
            - Update the in-memory dict to the new max.
        """
        if knowledge_date <= obs_date:
            return VintageEventResult(
                is_revision=False, watermark_advanced=False, new_watermark=None
            )

        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(
                    _INSERT_REVISION_LOG_SQL,
                    {
                        "source": source,
                        "obs_date": obs_date,
                        "knowledge_date": knowledge_date,
                    },
                )
                result = await session.execute(
                    _UPSERT_WATERMARK_SQL,
                    {"source": source, "watermark": knowledge_date},
                )
                new_wm: datetime.date = result.scalar_one()

        prev_wm = self._watermarks.get(source)
        advanced = prev_wm is None or new_wm > prev_wm
        self._watermarks[source] = new_wm
        return VintageEventResult(
            is_revision=True,
            watermark_advanced=advanced,
            new_watermark=new_wm,
        )
