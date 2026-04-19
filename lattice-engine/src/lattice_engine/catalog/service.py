"""CRUD service for ``catalog_entry``.

Step 14 surface only — single-row reads/writes, batch-enabled listing,
and ``record_run`` to update ``last_batch_run_*`` after a recompute. Step
17 will layer dimensional search and the query resolver on top of the
same store.
"""

from __future__ import annotations

import datetime
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

# Import via ``lattice_engine.models`` (not the cache submodule) so the
# declarative Base is loaded before cache.models begins class construction.
# Importing ``CatalogEntry`` directly from cache.models triggers a circular
# import because cache.models's first statement is ``from lattice_engine.models
# import Base``.
from lattice_engine.models import CatalogEntry
from lattice_engine.catalog.errors import (
    CatalogEntryNotFoundError,
    DuplicateSymbolError,
    InvalidCatalogEntryError,
)
from lattice_engine.catalog.models import (
    CatalogEntryCreate,
    CatalogEntryRead,
    CatalogEntryUpdate,
)


class CatalogService:
    """Async CRUD over ``catalog_entry``."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------

    async def create(self, payload: CatalogEntryCreate) -> CatalogEntryRead:
        entry = CatalogEntry(
            symbol=payload.symbol,
            kind=payload.kind,
            calc=payload.calc,
            params=payload.params,
            source=payload.source,
            country=payload.country,
            concept=payload.concept,
            frequency=payload.frequency,
            unit=payload.unit,
            canonical=payload.canonical,
            tags=payload.tags,
            batch_enabled=payload.batch_enabled,
            batch_history_depth=payload.batch_history_depth,
            batch_history_start=payload.batch_history_start,
            batch_schedule_cron=payload.batch_schedule_cron,
            description=payload.description,
        )
        async with self._session_factory() as session:
            try:
                async with session.begin():
                    session.add(entry)
            except IntegrityError as exc:
                raise self._translate_integrity_error(exc, payload.symbol) from exc

            # Refresh to capture server-side defaults (id, timestamps).
            await session.refresh(entry)
            return _to_read(entry)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    async def get(self, entry_id: uuid.UUID) -> CatalogEntryRead:
        async with self._session_factory() as session:
            entry = await session.get(CatalogEntry, entry_id)
            if entry is None:
                raise CatalogEntryNotFoundError(str(entry_id))
            return _to_read(entry)

    async def get_by_symbol(self, symbol: str) -> CatalogEntryRead:
        async with self._session_factory() as session:
            stmt = select(CatalogEntry).where(CatalogEntry.symbol == symbol)
            entry = (await session.execute(stmt)).scalar_one_or_none()
            if entry is None:
                raise CatalogEntryNotFoundError(symbol)
            return _to_read(entry)

    async def list(
        self,
        *,
        kind: str | None = None,
        batch_enabled: bool | None = None,
        country: str | None = None,
        concept: str | None = None,
        frequency: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[CatalogEntryRead]:
        stmt = select(CatalogEntry)
        if kind is not None:
            stmt = stmt.where(CatalogEntry.kind == kind)
        if batch_enabled is not None:
            stmt = stmt.where(CatalogEntry.batch_enabled.is_(batch_enabled))
        if country is not None:
            stmt = stmt.where(CatalogEntry.country == country)
        if concept is not None:
            stmt = stmt.where(CatalogEntry.concept == concept)
        if frequency is not None:
            stmt = stmt.where(CatalogEntry.frequency == frequency)
        stmt = stmt.order_by(CatalogEntry.symbol).limit(limit).offset(offset)

        async with self._session_factory() as session:
            rows = (await session.execute(stmt)).scalars().all()
            return [_to_read(r) for r in rows]

    async def list_batch_enabled(self) -> list[CatalogEntryRead]:
        """Convenience accessor used by :class:`BatchRunner`."""
        return await self.list(batch_enabled=True, limit=10_000)

    # ------------------------------------------------------------------
    # Update / Delete
    # ------------------------------------------------------------------

    async def update(
        self, entry_id: uuid.UUID, patch: CatalogEntryUpdate
    ) -> CatalogEntryRead:
        async with self._session_factory() as session:
            entry = await session.get(CatalogEntry, entry_id)
            if entry is None:
                raise CatalogEntryNotFoundError(str(entry_id))

            patch_data = patch.model_dump(exclude_unset=True)
            self._validate_patch(entry, patch_data)
            for key, value in patch_data.items():
                setattr(entry, key, value)
            target_symbol = patch_data.get("symbol", entry.symbol)

            try:
                await session.commit()
            except IntegrityError as exc:
                # commit() already rolled back the failed transaction; just
                # translate the DB error for the caller.
                raise self._translate_integrity_error(exc, target_symbol) from exc

            await session.refresh(entry)
            return _to_read(entry)

    async def delete(self, entry_id: uuid.UUID) -> None:
        async with self._session_factory() as session:
            entry = await session.get(CatalogEntry, entry_id)
            if entry is None:
                raise CatalogEntryNotFoundError(str(entry_id))
            await session.delete(entry)
            await session.commit()

    # ------------------------------------------------------------------
    # Batch run accounting
    # ------------------------------------------------------------------

    async def record_run(
        self,
        entry_id: uuid.UUID,
        *,
        status: str,
        ran_at: datetime.datetime | None = None,
        error: str | None = None,
    ) -> None:
        """Persist the outcome of the most recent batch attempt for an entry."""
        ran_at = ran_at or datetime.datetime.now(datetime.timezone.utc)
        async with self._session_factory() as session:
            entry = await session.get(CatalogEntry, entry_id)
            if entry is None:
                # Entry may have been deleted between scheduling and run; skip.
                return
            entry.last_batch_run_at = ran_at
            entry.last_batch_run_status = status
            entry.last_batch_run_error = error
            await session.commit()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_patch(entry: CatalogEntry, patch: dict[str, Any]) -> None:
        """Re-check business rules across the merged (entry + patch) state.

        Mirrors the CHECK constraints so we surface 400s with a clear message
        instead of leaking IntegrityError detail to the caller.
        """
        merged = {
            "kind": entry.kind,
            "calc": entry.calc,
            "params": entry.params,
            "source": entry.source,
            "batch_enabled": entry.batch_enabled,
            "batch_history_depth": entry.batch_history_depth,
            "batch_history_start": entry.batch_history_start,
        }
        merged.update({k: v for k, v in patch.items() if k in merged})

        # raw vs derived field discipline
        if merged["kind"] == "raw":
            if merged["source"] is None:
                raise InvalidCatalogEntryError("kind='raw' requires source")
            if merged["calc"] is not None or merged["params"] is not None:
                raise InvalidCatalogEntryError(
                    "kind='raw' must not set calc or params"
                )
        else:
            if merged["calc"] is None or merged["params"] is None:
                raise InvalidCatalogEntryError(
                    "kind='derived' requires both calc and params"
                )
            if merged["source"] is not None:
                raise InvalidCatalogEntryError(
                    "kind='derived' must not set source"
                )

        if (
            merged["batch_history_depth"] is not None
            and merged["batch_history_start"] is not None
        ):
            raise InvalidCatalogEntryError(
                "specify at most one of batch_history_depth and batch_history_start"
            )

        if merged["batch_enabled"]:
            if merged["kind"] == "raw":
                raise InvalidCatalogEntryError(
                    "batch_enabled is only valid for kind='derived'"
                )
            if (
                merged["batch_history_depth"] is None
                and merged["batch_history_start"] is None
            ):
                raise InvalidCatalogEntryError(
                    "batch_enabled=true requires batch_history_depth or "
                    "batch_history_start"
                )

    @staticmethod
    def _translate_integrity_error(
        exc: IntegrityError, symbol: str | None
    ) -> Exception:
        """Map common DB integrity violations to friendlier exceptions."""
        msg = str(exc.orig) if exc.orig is not None else str(exc)
        lower = msg.lower()
        if "catalog_entry_symbol_key" in lower or "duplicate key" in lower and "symbol" in lower:
            return DuplicateSymbolError(symbol or "<unknown>")
        if "uq_catalog_entry_canonical" in lower:
            return InvalidCatalogEntryError(
                "another canonical entry already exists for this "
                "(country, concept, frequency)"
            )
        return InvalidCatalogEntryError(msg)


def _to_read(entry: CatalogEntry) -> CatalogEntryRead:
    return CatalogEntryRead(
        id=entry.id,
        symbol=entry.symbol,
        kind=entry.kind,  # type: ignore[arg-type]
        calc=entry.calc,
        params=entry.params,
        source=entry.source,
        country=entry.country,
        concept=entry.concept,
        frequency=entry.frequency,
        unit=entry.unit,
        canonical=entry.canonical,
        tags=entry.tags or {},
        batch_enabled=entry.batch_enabled,
        batch_history_depth=entry.batch_history_depth,
        batch_history_start=entry.batch_history_start,
        batch_schedule_cron=entry.batch_schedule_cron,
        last_batch_run_at=entry.last_batch_run_at,
        last_batch_run_status=entry.last_batch_run_status,
        last_batch_run_error=entry.last_batch_run_error,
        description=entry.description,
        created_at=entry.created_at,
        updated_at=entry.updated_at,
    )
