"""BatchRunner — drives ExecutionEngine over batch-enabled catalog rows."""

from __future__ import annotations

import datetime
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import pytest_asyncio

from lattice_engine.batch.runner import BatchRunner
from lattice_engine.catalog.errors import CatalogEntryNotFoundError
from lattice_engine.catalog.models import CatalogEntryCreate
from lattice_engine.catalog.service import CatalogService
from lattice_engine.execution.engine import ExecutionEngine
from lattice_engine.execution.models import ExecutionMetadata, ExecutionResult


NY = ZoneInfo("America/New_York")


def _success_result(num_points: int = 30, cache_hit_pct: float = 50.0) -> ExecutionResult:
    idx = pd.bdate_range(end="2026-04-19", periods=num_points)
    metadata = ExecutionMetadata(
        total_time_ms=12.5,
        dag_nodes=2,
        cache_hit_nodes=1,
        computed_nodes=1,
        total_dispatches=1,
        node_details=[],
        calc_pack="test-pack",
    )
    # Force cache_hit_pct to the requested value via dag_nodes math.
    metadata.cache_hit_nodes = int(round(cache_hit_pct / 100.0 * metadata.dag_nodes))
    return ExecutionResult(data=pd.Series(1.0, index=idx, dtype=float), metadata=metadata)


def _payload(symbol: str, **overrides) -> CatalogEntryCreate:
    body: dict = dict(
        symbol=symbol,
        kind="derived",
        calc="rolling_mean",
        params={"source": "market_data:rate", "window": 20},
        country="US",
        concept=f"RATE_{symbol}",   # unique per symbol — avoids canonical clash on dim index
        frequency="D",
        batch_enabled=True,
        batch_history_depth=30,
    )
    body.update(overrides)
    return CatalogEntryCreate(**body)


@pytest_asyncio.fixture
async def mock_engine() -> AsyncMock:
    engine = AsyncMock(spec=ExecutionEngine)
    engine.execute = AsyncMock(return_value=_success_result())
    return engine


@pytest_asyncio.fixture
async def runner(mock_engine, catalog_service: CatalogService) -> BatchRunner:
    return BatchRunner(mock_engine, catalog_service, market_timezone=NY)


# ---------------------------------------------------------------------------
# History range resolution
# ---------------------------------------------------------------------------


class TestRangeResolution:
    async def test_history_depth_anchored_to_market_today(
        self, runner, mock_engine, catalog_service
    ) -> None:
        await catalog_service.create(_payload("a", batch_history_depth=10))
        report = await runner.run_all()
        assert report.success_count == 1
        call = mock_engine.execute.await_args
        today_ny = datetime.datetime.now(NY).date()
        assert call.kwargs["end_date"] == today_ny
        assert call.kwargs["start_date"] == today_ny - datetime.timedelta(days=10)
        assert call.kwargs["mode"] == "eod"
        assert call.kwargs["as_of"] is None

    async def test_history_start_used_directly(
        self, runner, mock_engine, catalog_service
    ) -> None:
        anchor = datetime.date(1990, 1, 1)
        await catalog_service.create(
            _payload(
                "b", batch_history_depth=None, batch_history_start=anchor,
            ),
        )
        await runner.run_all()
        call = mock_engine.execute.await_args
        assert call.kwargs["start_date"] == anchor


# ---------------------------------------------------------------------------
# run_all
# ---------------------------------------------------------------------------


class TestRunAll:
    async def test_only_runs_batch_enabled(
        self, runner, mock_engine, catalog_service
    ) -> None:
        await catalog_service.create(_payload("on"))
        await catalog_service.create(
            _payload("off", batch_enabled=False, batch_history_depth=None),
        )
        report = await runner.run_all()
        assert {e.symbol for e in report.entries} == {"on"}
        assert mock_engine.execute.await_count == 1

    async def test_records_run_status_on_each_entry(
        self, runner, mock_engine, catalog_service
    ) -> None:
        await catalog_service.create(_payload("a"))
        await runner.run_all()
        fetched = await catalog_service.get_by_symbol("a")
        assert fetched.last_batch_run_status == "success"
        assert fetched.last_batch_run_at is not None
        assert fetched.last_batch_run_error is None

    async def test_failure_does_not_abort_run(
        self, mock_engine, catalog_service
    ) -> None:
        # First entry blows up, second succeeds.
        results_iter = iter([
            RuntimeError("boom"),
            _success_result(),
        ])

        async def side_effect(*args, **kwargs):
            outcome = next(results_iter)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        mock_engine.execute = AsyncMock(side_effect=side_effect)
        runner = BatchRunner(mock_engine, catalog_service, market_timezone=NY)

        await catalog_service.create(_payload("first"))
        await catalog_service.create(_payload("second"))
        report = await runner.run_all()

        assert report.error_count == 1
        assert report.success_count == 1
        statuses = {e.symbol: e.status for e in report.entries}
        assert statuses == {"first": "error", "second": "success"}
        # Error message persisted on the failing entry.
        first = await catalog_service.get_by_symbol("first")
        assert first.last_batch_run_status == "error"
        assert "RuntimeError: boom" in (first.last_batch_run_error or "")


# ---------------------------------------------------------------------------
# Idempotency — second run is a cache-hit no-op from the engine's POV
# ---------------------------------------------------------------------------


class TestIdempotency:
    async def test_back_to_back_run_is_safe(
        self, runner, mock_engine, catalog_service
    ) -> None:
        await catalog_service.create(_payload("a"))
        first = await runner.run_all()
        second = await runner.run_all()
        assert first.success_count == 1
        assert second.success_count == 1
        # Two dispatches to the engine — engine internally short-circuits via cache.
        assert mock_engine.execute.await_count == 2


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------


class TestFilters:
    async def test_run_by_symbol(self, runner, catalog_service) -> None:
        await catalog_service.create(_payload("a"))
        await catalog_service.create(_payload("b"))
        report = await runner.run_by_symbol("a")
        assert {e.symbol for e in report.entries} == {"a"}

    async def test_run_by_symbol_unknown_404(self, runner) -> None:
        with pytest.raises(CatalogEntryNotFoundError):
            await runner.run_by_symbol("nope")

    async def test_run_by_symbol_disabled_rejected(
        self, runner, catalog_service
    ) -> None:
        await catalog_service.create(
            _payload(
                "off", batch_enabled=False, batch_history_depth=None,
            ),
        )
        with pytest.raises(ValueError, match="batch_enabled=false"):
            await runner.run_by_symbol("off")

    async def test_run_by_calc(self, runner, catalog_service) -> None:
        await catalog_service.create(_payload("a", calc="rolling_mean"))
        await catalog_service.create(_payload("b", calc="rolling_std"))
        report = await runner.run_by_calc("rolling_mean")
        assert {e.symbol for e in report.entries} == {"a"}
