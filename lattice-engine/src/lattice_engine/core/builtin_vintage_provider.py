"""Built-in vintage-aware provider backed by ``core_data_vintage`` table.

Serves as the fallback vintage store for users without external
infrastructure (Snowflake, ALFRED, etc.). Data lands via
``POST /data/inject`` with an explicit ``knowledge_date`` — routed here by
:class:`DataInjectionService` when the target source resolves to a
``BuiltinVintageProvider``.

Reads use ``ROW_NUMBER()`` to collapse each ``observation_date`` to the
latest vintage whose ``knowledge_date <= as_of`` (or unconstrained if
``as_of is None``).
"""

from __future__ import annotations

from datetime import date

import pandas as pd
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from lattice_engine.core.errors import DataNotFoundError
from lattice_engine.core.provider import CoreDataProvider, FetchResult


_FETCH_LATEST_SQL = text("""
    SELECT observation_date, value, knowledge_date
    FROM (
        SELECT observation_date, value, knowledge_date,
               ROW_NUMBER() OVER (
                   PARTITION BY observation_date
                   ORDER BY knowledge_date DESC
               ) AS rn
        FROM core_data_vintage
        WHERE source = :source
          AND observation_date BETWEEN :start_date AND :end_date
    ) ranked
    WHERE rn = 1
    ORDER BY observation_date
""")


_FETCH_AS_OF_SQL = text("""
    SELECT observation_date, value, knowledge_date
    FROM (
        SELECT observation_date, value, knowledge_date,
               ROW_NUMBER() OVER (
                   PARTITION BY observation_date
                   ORDER BY knowledge_date DESC
               ) AS rn
        FROM core_data_vintage
        WHERE source = :source
          AND observation_date BETWEEN :start_date AND :end_date
          AND knowledge_date <= :as_of
    ) ranked
    WHERE rn = 1
    ORDER BY observation_date
""")


_LIST_IDENTIFIERS_SQL = text("""
    SELECT DISTINCT source FROM core_data_vintage
    WHERE source LIKE :prefix_pattern
    ORDER BY source
""")


class BuiltinVintageProvider(CoreDataProvider):
    """Vintage-aware provider against the local ``core_data_vintage`` table.

    Unlike CSV, every observation carries its own ``knowledge_date``.
    Multiple vintages per observation are stored (composite PK on
    ``source + observation_date + knowledge_date``); the provider always
    returns the latest vintage visible under the current ``as_of``.
    """

    def __init__(
        self,
        prefix: str,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        self._prefix = prefix
        self._session_factory = session_factory

    @property
    def prefix(self) -> str:
        return self._prefix

    def supports_vintage(self) -> bool:
        return True

    async def fetch(
        self,
        identifier: str,
        start_date: date,
        end_date: date,
        as_of: date | None = None,
    ) -> FetchResult:
        source = f"{self._prefix}:{identifier}"

        if as_of is None:
            sql = _FETCH_LATEST_SQL
            params = {
                "source": source,
                "start_date": start_date,
                "end_date": end_date,
            }
        else:
            sql = _FETCH_AS_OF_SQL
            params = {
                "source": source,
                "start_date": start_date,
                "end_date": end_date,
                "as_of": as_of,
            }

        async with self._session_factory() as session:
            result = await session.execute(sql, params)
            rows = result.fetchall()

        if not rows:
            empty = pd.Series(dtype=float, name=source)
            empty.index = pd.DatetimeIndex([])
            return FetchResult(data=empty, vintages={})

        observations = [r[0] for r in rows]
        values = [r[1] for r in rows]
        vintages = {r[0]: r[2] for r in rows}

        idx = pd.DatetimeIndex([pd.Timestamp(d) for d in observations])
        series = pd.Series(values, index=idx, dtype=float, name=source)
        return FetchResult(data=series, vintages=vintages)

    async def list_identifiers(self) -> list[str]:
        pattern = f"{self._prefix}:%"
        async with self._session_factory() as session:
            result = await session.execute(
                _LIST_IDENTIFIERS_SQL, {"prefix_pattern": pattern}
            )
            rows = result.fetchall()
        prefix_with_colon = f"{self._prefix}:"
        return sorted(
            row[0][len(prefix_with_colon):] for row in rows
        )

    async def validate(self) -> None:
        """No-op validation — the table is created by migration. A fresh
        install with no data injected yet is a valid state."""
        async with self._session_factory() as session:
            # Smoke-test the connection by running a harmless query.
            await session.execute(text("SELECT 1"))
