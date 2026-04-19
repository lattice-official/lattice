"""Tests for execution engine cache interaction scenarios.

Uses a real database and mock workers/DAG resolver to test the cache
hit/miss/gap logic in isolation.
"""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest
import pytest_asyncio

from lattice_engine.cache.store import CacheStatus, CacheStore
from lattice_engine.dag.hashing import compute_params_hash
from lattice_engine.dag.models import DAGEdge, DAGNode, ResolvedDAG
from lattice_engine.execution.engine import ExecutionEngine
from lattice_engine.execution.errors import ComputationError
from lattice_engine.workers.models import ComputeResult

from lattice_sdk.protocol import serialize_series


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_series(start: date, end: date, value: float = 1.0) -> pd.Series:
    """Create a daily pd.Series from start to end (weekdays only)."""
    idx = pd.bdate_range(start, end)
    return pd.Series(value, index=idx, dtype=float)


def _build_two_node_dag(
    start: date,
    end: date,
    lookback: int = 0,
) -> ResolvedDAG:
    """Build a minimal 2-node DAG: core_data -> calc."""
    from lattice_engine.dag.lookback import estimate_calendar_days_for_lookback

    calc_hash = compute_params_hash({"source": "market_data:x"})
    core_hash = compute_params_hash({})
    calc_id = f"my_calc:{calc_hash}"
    core_id = f"market_data:x:{core_hash}"

    lb_days = estimate_calendar_days_for_lookback(lookback)

    calc_node = DAGNode(
        id=calc_id,
        calc_name="my_calc",
        resolved_params={"source": "market_data:x"},
        params_hash=calc_hash,
        calc_pack="test-pack",
        lookback=lookback,
        is_core_data=False,
        output_range=(start, end),
        input_range=(start - timedelta(days=lb_days), end),
    )
    core_node = DAGNode(
        id=core_id,
        calc_name="market_data:x",
        resolved_params={},
        params_hash=core_hash,
        calc_pack="__core__",
        lookback=0,
        is_core_data=True,
        output_range=(start - timedelta(days=lb_days), end),
        input_range=(start - timedelta(days=lb_days), end),
    )

    return ResolvedDAG(
        nodes={core_id: core_node, calc_id: calc_node},
        edges=[DAGEdge(parent_id=calc_id, child_id=core_id, arg_name="data")],
        execution_order=[core_id, calc_id],
        root_node_id=calc_id,
    )


def _mock_dag_resolver(dag: ResolvedDAG) -> MagicMock:
    resolver = MagicMock()
    resolver.resolve.return_value = dag
    return resolver


def _mock_worker_manager(
    return_series: pd.Series | None = None,
) -> MagicMock:
    """Mock WorkerManager that returns a configurable series."""

    async def dispatch(calc_name: str, request):
        series = return_series if return_series is not None else pd.Series(dtype=float)
        return ComputeResult.from_success(
            data=serialize_series(series),
            request_id=request.request_id,
        )

    wm = MagicMock()
    wm.dispatch = AsyncMock(side_effect=dispatch)
    return wm


def _mock_core_data(series: pd.Series | None = None) -> MagicMock:
    """Mock CoreDataRegistry."""
    cd = MagicMock()

    from lattice_engine.core.provider import FetchResult

    async def fetch(source, start_date, end_date):
        if series is not None:
            mask = (series.index.date >= start_date) & (
                series.index.date <= end_date
            )
            sliced = series[mask]
        else:
            sliced = _make_series(start_date, end_date)
        vintages = {idx.date(): idx.date() for idx in sliced.index}
        return FetchResult(data=sliced, vintages=vintages)

    cd.fetch = AsyncMock(side_effect=fetch)
    cd.is_core_data.return_value = True
    return cd


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


START = date(2025, 1, 1)
END = date(2025, 6, 30)


class TestFullMiss:
    @pytest.mark.asyncio
    async def test_first_request_dispatches(self, cache_store: CacheStore) -> None:
        worker_output = _make_series(START, END)
        dag = _build_two_node_dag(START, END)
        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=_mock_worker_manager(worker_output),
            core_data=_mock_core_data(),
            dag_resolver=_mock_dag_resolver(dag),
        )

        result = await engine.execute("my_calc", {"source": "market_data:x"}, START, END)

        assert not result.data.empty
        assert result.metadata.computed_nodes > 0
        assert result.metadata.total_dispatches >= 1


class TestFullHit:
    @pytest.mark.asyncio
    async def test_second_request_cache_hit(self, cache_store: CacheStore) -> None:
        worker_output = _make_series(START, END)
        dag = _build_two_node_dag(START, END)
        core_data = _mock_core_data()

        wm = _mock_worker_manager(worker_output)
        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=wm,
            core_data=core_data,
            dag_resolver=_mock_dag_resolver(dag),
        )

        # First request
        await engine.execute("my_calc", {"source": "market_data:x"}, START, END)

        # Second identical request
        wm.dispatch.reset_mock()
        result = await engine.execute("my_calc", {"source": "market_data:x"}, START, END)

        assert result.metadata.cache_hit_pct == 100.0
        assert result.metadata.total_dispatches == 0
        wm.dispatch.assert_not_called()


class TestPartialGapAfter:
    @pytest.mark.asyncio
    async def test_right_extension(self, cache_store: CacheStore) -> None:
        """Request [Jan-Jun], then [Jan-Dec] — only [Jul-Dec] dispatched."""
        mid = date(2025, 6, 30)
        full_end = date(2025, 12, 31)

        first_output = _make_series(START, mid)
        first_dag = _build_two_node_dag(START, mid)
        core_data = _mock_core_data(_make_series(date(2024, 1, 1), full_end))

        wm = _mock_worker_manager(first_output)
        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=wm,
            core_data=core_data,
            dag_resolver=_mock_dag_resolver(first_dag),
        )

        # First request: Jan-Jun
        await engine.execute("my_calc", {"source": "market_data:x"}, START, mid)

        # Second request: Jan-Dec (extends right)
        second_output = _make_series(START, full_end)
        wm2 = _mock_worker_manager(second_output)
        second_dag = _build_two_node_dag(START, full_end)
        engine2 = ExecutionEngine(
            cache=cache_store,
            worker_manager=wm2,
            core_data=core_data,
            dag_resolver=_mock_dag_resolver(second_dag),
        )

        result = await engine2.execute(
            "my_calc", {"source": "market_data:x"}, START, full_end
        )

        # Should dispatch once for the gap (not full recompute)
        calc_dispatches = [
            log
            for log in result.metadata.node_details
            if log.calc_name == "my_calc"
        ]
        assert len(calc_dispatches) == 1
        assert calc_dispatches[0].dispatches == 1
        assert calc_dispatches[0].cache_status == CacheStatus.PARTIAL


class TestWorkerError:
    @pytest.mark.asyncio
    async def test_error_propagates(self, cache_store: CacheStore) -> None:
        dag = _build_two_node_dag(START, END)

        async def failing_dispatch(calc_name, request):
            return ComputeResult.from_error(
                {"error_type": "ValueError", "message": "boom"},
                request_id=request.request_id,
            )

        wm = MagicMock()
        wm.dispatch = AsyncMock(side_effect=failing_dispatch)

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=wm,
            core_data=_mock_core_data(),
            dag_resolver=_mock_dag_resolver(dag),
        )

        with pytest.raises(ComputationError) as exc_info:
            await engine.execute("my_calc", {"source": "market_data:x"}, START, END)

        assert "boom" in str(exc_info.value)
        assert exc_info.value.calc_name == "my_calc"


class TestModeValidation:
    @pytest.mark.asyncio
    async def test_unsupported_mode_rejected(self, cache_store: CacheStore) -> None:
        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=MagicMock(),
            core_data=MagicMock(),
            dag_resolver=MagicMock(),
        )
        with pytest.raises(ValueError, match="Unsupported mode"):
            await engine.execute("x", {}, START, END, mode="bogus")

    @pytest.mark.asyncio
    async def test_live_mode_rejected_without_context(
        self, cache_store: CacheStore
    ) -> None:
        """Live mode raises ValueError when engine has no LiveExecutionContext."""
        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=MagicMock(),
            core_data=MagicMock(),
            dag_resolver=MagicMock(),
        )
        with pytest.raises(ValueError, match="Unsupported mode"):
            await engine.execute("x", {}, START, END, mode="live")


class TestMetadata:
    @pytest.mark.asyncio
    async def test_metadata_accuracy(self, cache_store: CacheStore) -> None:
        worker_output = _make_series(START, END)
        dag = _build_two_node_dag(START, END)
        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=_mock_worker_manager(worker_output),
            core_data=_mock_core_data(),
            dag_resolver=_mock_dag_resolver(dag),
        )

        result = await engine.execute("my_calc", {"source": "market_data:x"}, START, END)
        meta = result.metadata

        assert meta.dag_nodes == 2
        assert meta.total_time_ms > 0
        assert len(meta.node_details) == 2
        assert meta.to_dict()["dag_nodes"] == 2
