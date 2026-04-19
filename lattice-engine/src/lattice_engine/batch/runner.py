"""BatchRunner — drive ``ExecutionEngine.execute`` over batch-enabled entries."""

from __future__ import annotations

import datetime
import logging
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo

from lattice_engine.batch.models import BatchEntryResult, BatchRunReport
from lattice_engine.catalog.errors import CatalogEntryNotFoundError
from lattice_engine.catalog.models import CatalogEntryRead
from lattice_engine.catalog.service import CatalogService
from lattice_engine.execution.engine import ExecutionEngine

logger = logging.getLogger("lattice.batch")


class BatchRunner:
    """Execute batch-enabled catalog entries through the standard engine.

    Sequential by design: a later entry that consumes data computed by an
    earlier entry benefits from the populated cache. No retry, no
    parallelism in v1.
    """

    def __init__(
        self,
        engine: ExecutionEngine,
        catalog: CatalogService,
        market_timezone: ZoneInfo,
    ) -> None:
        self._engine = engine
        self._catalog = catalog
        self._market_timezone = market_timezone

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run_all(self) -> BatchRunReport:
        entries = await self._catalog.list_batch_enabled()
        return await self._run_entries(entries)

    async def run_by_symbol(self, symbol: str) -> BatchRunReport:
        try:
            entry = await self._catalog.get_by_symbol(symbol)
        except CatalogEntryNotFoundError:
            raise
        if not entry.batch_enabled:
            raise ValueError(
                f"catalog entry {symbol!r} has batch_enabled=false; "
                "enable it before triggering a batch run"
            )
        return await self._run_entries([entry])

    async def run_by_calc(
        self, calc: str, params: dict[str, Any] | None = None
    ) -> BatchRunReport:
        """Filter batch-enabled entries by calc (and optional exact params).

        Useful when an external scheduler already partitions the universe
        by calc but doesn't carry catalog symbols.
        """
        entries = await self._catalog.list_batch_enabled()
        matching = [e for e in entries if e.calc == calc]
        if params is not None:
            matching = [e for e in matching if e.params == params]
        return await self._run_entries(matching)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _run_entries(
        self, entries: list[CatalogEntryRead]
    ) -> BatchRunReport:
        report = BatchRunReport(started_at=self._utc_now())
        for entry in entries:
            result = await self._run_one(entry)
            report.add(result)
        report.completed_at = self._utc_now()
        return report

    async def _run_one(self, entry: CatalogEntryRead) -> BatchEntryResult:
        # Defensive: a derived-only entry is the only thing batch can run.
        # The catalog CHECK constraint already enforces this; a manual
        # ``run_by_calc`` call cannot bypass it because raw entries have
        # ``calc IS NULL`` and therefore never match.
        assert entry.kind == "derived" and entry.calc is not None
        assert entry.params is not None

        started = self._utc_now()
        start_date, end_date = self._resolve_range(entry)
        try:
            result = await self._engine.execute(
                calc_name=entry.calc,
                params=entry.params,
                start_date=start_date,
                end_date=end_date,
                mode="eod",
                as_of=None,
            )
            completed = self._utc_now()
            outcome = BatchEntryResult(
                entry_id=entry.id,
                symbol=entry.symbol,
                calc=entry.calc,
                params=entry.params,
                status="success",
                started_at=started,
                completed_at=completed,
                data_points=len(result.data),
                cache_hit_pct=result.metadata.cache_hit_pct,
                computation_time_ms=result.metadata.total_time_ms,
            )
            await self._catalog.record_run(
                entry.id, status="success", ran_at=completed, error=None,
            )
            logger.info(
                "batch_entry_success symbol=%s calc=%s points=%d cache_hit_pct=%.1f",
                entry.symbol, entry.calc, outcome.data_points, outcome.cache_hit_pct,
            )
            return outcome
        except Exception as exc:  # noqa: BLE001  — failure isolation is the point
            completed = self._utc_now()
            error_msg = f"{type(exc).__name__}: {exc}"
            outcome = BatchEntryResult(
                entry_id=entry.id,
                symbol=entry.symbol,
                calc=entry.calc,
                params=entry.params,
                status="error",
                started_at=started,
                completed_at=completed,
                error=error_msg,
            )
            await self._catalog.record_run(
                entry.id, status="error", ran_at=completed, error=error_msg,
            )
            logger.exception(
                "batch_entry_error symbol=%s calc=%s", entry.symbol, entry.calc,
            )
            return outcome

    def _resolve_range(
        self, entry: CatalogEntryRead
    ) -> tuple[datetime.date, datetime.date]:
        """Return ``(start, end)`` for ``entry``, anchored on market today."""
        end = self._market_today()
        if entry.batch_history_start is not None:
            start = entry.batch_history_start
        else:
            assert entry.batch_history_depth is not None
            start = end - datetime.timedelta(days=entry.batch_history_depth)
        if start > end:
            # Operator misconfiguration — clamp so the engine receives a valid range.
            start = end
        return start, end

    def _market_today(self) -> datetime.date:
        return datetime.datetime.now(self._market_timezone).date()

    @staticmethod
    def _utc_now() -> datetime.datetime:
        return datetime.datetime.now(datetime.timezone.utc)
