"""Integration tests for the ExecutionEngine.

Uses a real database for caching and mock workers for computation.
Tests the full end-to-end flow from DAG resolution to result return.
"""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest
import pytest_asyncio

import math

from lattice_engine.cache.store import CacheStatus, CacheStore
from lattice_engine.core.provider import FetchResult
from lattice_engine.dag.hashing import compute_params_hash
from lattice_engine.dag.models import DAGEdge, DAGNode, ResolvedDAG


def _legacy_cal_days(n: int) -> int:
    """Legacy bd→calendar-day heuristic used by stale test fixtures."""
    return 0 if n <= 0 else math.ceil(n * 1.6)
from lattice_engine.execution.engine import ExecutionEngine
from lattice_engine.execution.models import ExecutionResult
from lattice_engine.workers.models import ComputeResult

from lattice_sdk.protocol import deserialize_series, serialize_series


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_series(start: date, end: date, value: float = 1.0) -> pd.Series:
    idx = pd.bdate_range(start, end)
    return pd.Series(value, index=idx, dtype=float)


def _to_fetch_result(series: pd.Series) -> FetchResult:
    """Wrap a pd.Series in a FetchResult with kd==obs for every row."""
    vintages = {idx.date(): idx.date() for idx in series.index}
    return FetchResult(data=series, vintages=vintages)


def _build_three_node_dag(
    start: date, end: date
) -> ResolvedDAG:
    """3-node chain: core_data -> intermediate -> root."""
    core_hash = compute_params_hash({})
    inter_hash = compute_params_hash({"source": "market_data:x", "window": 20})
    root_hash = compute_params_hash({
        "source": {"calc": "intermediate", "params": {"source": "market_data:x", "window": 20}},
        "window": 60,
    })

    core_id = f"market_data:x:{core_hash}"
    inter_id = f"intermediate:{inter_hash}"
    root_id = f"root_calc:{root_hash}"

    lb_inter = _legacy_cal_days(20)
    lb_root = _legacy_cal_days(60)

    root_node = DAGNode(
        id=root_id, calc_name="root_calc",
        resolved_params={"source": {"calc": "intermediate", "params": {"source": "market_data:x", "window": 20}}, "window": 60},
        params_hash=root_hash, calc_pack="pack-a", lookback=60, is_core_data=False,
        output_range=(start, end),
        input_range=(start - timedelta(days=lb_root), end),
    )
    inter_node = DAGNode(
        id=inter_id, calc_name="intermediate",
        resolved_params={"source": "market_data:x", "window": 20},
        params_hash=inter_hash, calc_pack="pack-b", lookback=20, is_core_data=False,
        output_range=(start - timedelta(days=lb_root), end),
        input_range=(start - timedelta(days=lb_root) - timedelta(days=lb_inter), end),
    )
    core_node = DAGNode(
        id=core_id, calc_name="market_data:x",
        resolved_params={}, params_hash=core_hash, calc_pack="__core__",
        lookback=0, is_core_data=True,
        output_range=(start - timedelta(days=lb_root) - timedelta(days=lb_inter), end),
        input_range=(start - timedelta(days=lb_root) - timedelta(days=lb_inter), end),
    )

    return ResolvedDAG(
        nodes={core_id: core_node, inter_id: inter_node, root_id: root_node},
        edges=[
            DAGEdge(parent_id=root_id, child_id=inter_id, arg_name="data"),
            DAGEdge(parent_id=inter_id, child_id=core_id, arg_name="data"),
        ],
        execution_order=[core_id, inter_id, root_id],
        root_node_id=root_id,
    )


def _build_alignment_dag(start: date, end: date) -> ResolvedDAG:
    """DAG with two core data deps and inner alignment."""
    core_a_hash = compute_params_hash({})
    core_b_hash = compute_params_hash({})
    calc_hash = compute_params_hash({"long": "market_data:a", "short": "market_data:b"})

    core_a_id = f"market_data:a:{core_a_hash}"
    core_b_id = f"market_data:b:{core_b_hash}"
    calc_id = f"spread:{calc_hash}"

    calc_node = DAGNode(
        id=calc_id, calc_name="spread",
        resolved_params={"long": "market_data:a", "short": "market_data:b"},
        params_hash=calc_hash, calc_pack="pack", lookback=0, is_core_data=False,
        output_range=(start, end), input_range=(start, end),
    )
    core_a_node = DAGNode(
        id=core_a_id, calc_name="market_data:a",
        resolved_params={}, params_hash=core_a_hash, calc_pack="__core__",
        lookback=0, is_core_data=True,
        output_range=(start, end), input_range=(start, end),
    )
    core_b_node = DAGNode(
        id=core_b_id, calc_name="market_data:b",
        resolved_params={}, params_hash=core_b_hash, calc_pack="__core__",
        lookback=0, is_core_data=True,
        output_range=(start, end), input_range=(start, end),
    )

    return ResolvedDAG(
        nodes={core_a_id: core_a_node, core_b_id: core_b_node, calc_id: calc_node},
        edges=[
            DAGEdge(parent_id=calc_id, child_id=core_a_id, arg_name="long_rate", align="inner"),
            DAGEdge(parent_id=calc_id, child_id=core_b_id, arg_name="short_rate", align="inner"),
        ],
        execution_order=[core_a_id, core_b_id, calc_id],
        root_node_id=calc_id,
    )


class MockWorkerManager:
    """Captures dispatch calls and returns configurable results."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self._handler: object = None

    def set_handler(self, handler) -> None:
        self._handler = handler

    async def dispatch(self, calc_name, request):
        self.calls.append((calc_name, request))
        if self._handler:
            return await self._handler(calc_name, request)
        # Default: return an identity series based on inputs
        if request.inputs:
            first_input = deserialize_series(
                list(request.inputs.values())[0]
            )
            return ComputeResult.from_success(
                data=serialize_series(first_input),
                request_id=request.request_id,
            )
        return ComputeResult.from_success(
            data=serialize_series(pd.Series(dtype=float)),
            request_id=request.request_id,
        )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


START = date(2025, 1, 1)
END = date(2025, 6, 30)


class TestThreeNodeChain:
    @pytest.mark.asyncio
    async def test_leaf_first_execution(self, cache_store: CacheStore) -> None:
        dag = _build_three_node_dag(START, END)
        wm = MockWorkerManager()

        # Core data source
        core_data = MagicMock()
        core_start = dag.nodes[dag.execution_order[0]].input_range[0]
        core_series = _make_series(core_start, END)

        async def fetch(source, start_date, end_date):
            mask = (core_series.index.date >= start_date) & (
                core_series.index.date <= end_date
            )
            return _to_fetch_result(core_series[mask])

        core_data.fetch = AsyncMock(side_effect=fetch)
        core_data.is_core_data.return_value = True

        resolver = MagicMock()
        resolver.resolve.return_value = dag

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=wm,
            core_data=core_data,
            dag_resolver=resolver,
        )

        result = await engine.execute("root_calc", {}, START, END)

        # Both intermediate and root should be dispatched
        assert len(wm.calls) == 2
        assert wm.calls[0][0] == "intermediate"
        assert wm.calls[1][0] == "root_calc"

        # Result is trimmed to [START, END]
        assert result.data.index[0].date() >= START
        assert result.data.index[-1].date() <= END

    @pytest.mark.asyncio
    async def test_intermediate_cached_independently(
        self, cache_store: CacheStore
    ) -> None:
        """After first run, intermediate should have its own cache entry."""
        dag = _build_three_node_dag(START, END)
        wm = MockWorkerManager()

        core_data = MagicMock()
        core_start = dag.nodes[dag.execution_order[0]].input_range[0]
        core_series = _make_series(core_start, END)

        async def fetch(source, start_date, end_date):
            mask = (core_series.index.date >= start_date) & (
                core_series.index.date <= end_date
            )
            return _to_fetch_result(core_series[mask])

        core_data.fetch = AsyncMock(side_effect=fetch)
        core_data.is_core_data.return_value = True

        resolver = MagicMock()
        resolver.resolve.return_value = dag

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=wm,
            core_data=core_data,
            dag_resolver=resolver,
        )

        await engine.execute("root_calc", {}, START, END)

        # Verify intermediate has a cache entry
        inter_node = dag.nodes[dag.execution_order[1]]
        series_id = await cache_store.get_or_create_series(
            calc_name=inter_node.calc_name,
            params_hash=inter_node.params_hash,
            params=inter_node.resolved_params,
            calc_pack=inter_node.calc_pack,
        )
        cached_range = await cache_store.read_full_range(series_id)
        assert cached_range[0] is not None  # cached_from set
        assert cached_range[1] is not None  # cached_to set


class TestCrossPackDependency:
    @pytest.mark.asyncio
    async def test_data_flows_through_engine(
        self, cache_store: CacheStore
    ) -> None:
        """Nodes in different calc packs communicate through the engine."""
        dag = _build_three_node_dag(START, END)
        # Verify they're in different packs
        inter_node = dag.nodes[dag.execution_order[1]]
        root_node = dag.nodes[dag.root_node_id]
        assert inter_node.calc_pack != root_node.calc_pack

        wm = MockWorkerManager()
        core_data = MagicMock()
        core_start = dag.nodes[dag.execution_order[0]].input_range[0]
        core_series = _make_series(core_start, END)

        async def fetch(source, start_date, end_date):
            mask = (core_series.index.date >= start_date) & (
                core_series.index.date <= end_date
            )
            return _to_fetch_result(core_series[mask])

        core_data.fetch = AsyncMock(side_effect=fetch)
        core_data.is_core_data.return_value = True

        resolver = MagicMock()
        resolver.resolve.return_value = dag

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=wm,
            core_data=core_data,
            dag_resolver=resolver,
        )

        result = await engine.execute("root_calc", {}, START, END)
        assert not result.data.empty

        # Both dispatches happened to different calc packs
        dispatched_calcs = [c[0] for c in wm.calls]
        assert "intermediate" in dispatched_calcs
        assert "root_calc" in dispatched_calcs


class TestAlignmentIntegration:
    @pytest.mark.asyncio
    async def test_inner_alignment_applied(
        self, cache_store: CacheStore
    ) -> None:
        dag = _build_alignment_dag(START, END)

        # Core data with different date ranges
        async def fetch(source, start_date, end_date):
            if "market_data:a" in source:
                # A has weekdays only
                return _to_fetch_result(
                    _make_series(start_date, end_date, value=10.0)
                )
            else:
                # B has slightly different range (shifted by 1 day)
                actual_start = start_date + timedelta(days=1)
                return _to_fetch_result(
                    _make_series(actual_start, end_date, value=5.0)
                )

        core_data = MagicMock()
        core_data.fetch = AsyncMock(side_effect=fetch)
        core_data.is_core_data.return_value = True

        wm = MockWorkerManager()
        resolver = MagicMock()
        resolver.resolve.return_value = dag

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=wm,
            core_data=core_data,
            dag_resolver=resolver,
        )

        result = await engine.execute("spread", {}, START, END)

        # Verify the worker was called with aligned inputs
        assert len(wm.calls) == 1
        _, request = wm.calls[0]

        # Both inputs should be present
        assert "long_rate" in request.inputs
        assert "short_rate" in request.inputs

        # Deserialize and verify alignment was applied
        long_series = deserialize_series(request.inputs["long_rate"])
        short_series = deserialize_series(request.inputs["short_rate"])

        # With inner alignment, both should have the same dates
        pd.testing.assert_index_equal(long_series.index, short_series.index)


class TestResultSerialization:
    @pytest.mark.asyncio
    async def test_to_dict(self, cache_store: CacheStore) -> None:
        from lattice_engine.dag.models import DAGEdge, DAGNode, ResolvedDAG

        core_hash = compute_params_hash({})
        calc_hash = compute_params_hash({"source": "market_data:x"})
        core_id = f"market_data:x:{core_hash}"
        calc_id = f"my_calc:{calc_hash}"

        dag = ResolvedDAG(
            nodes={
                core_id: DAGNode(
                    id=core_id, calc_name="market_data:x",
                    resolved_params={}, params_hash=core_hash,
                    calc_pack="__core__", lookback=0, is_core_data=True,
                    output_range=(START, END), input_range=(START, END),
                ),
                calc_id: DAGNode(
                    id=calc_id, calc_name="my_calc",
                    resolved_params={"source": "market_data:x"},
                    params_hash=calc_hash, calc_pack="pack",
                    lookback=0, is_core_data=False,
                    output_range=(START, END), input_range=(START, END),
                ),
            },
            edges=[DAGEdge(parent_id=calc_id, child_id=core_id, arg_name="data")],
            execution_order=[core_id, calc_id],
            root_node_id=calc_id,
        )

        worker_output = _make_series(START, END)

        async def dispatch(calc_name, request):
            return ComputeResult.from_success(
                data=serialize_series(worker_output),
                request_id=request.request_id,
            )

        wm = MagicMock()
        wm.dispatch = AsyncMock(side_effect=dispatch)

        core_data = MagicMock()
        core_data.fetch = AsyncMock(
            return_value=_to_fetch_result(_make_series(START, END))
        )
        core_data.is_core_data.return_value = True

        resolver = MagicMock()
        resolver.resolve.return_value = dag

        engine = ExecutionEngine(
            cache=cache_store, worker_manager=wm,
            core_data=core_data, dag_resolver=resolver,
        )

        result = await engine.execute("my_calc", {"source": "market_data:x"}, START, END)
        d = result.to_dict()

        assert "data" in d
        assert "metadata" in d
        assert d["metadata"]["dag_nodes"] == 2
