"""Integration tests for live mode execution.

Uses a real database for caching, mock workers, and a real LiveDataStore.
Tests the full flow: historical from cache, today from live injection,
staleness thresholds, and EOD cutover.
"""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import pytest_asyncio

from lattice_engine.cache.store import CacheStatus, CacheStore
from lattice_engine.core.live_store import LiveDataStore
from lattice_engine.core.staleness import StalenessConfig, StalenessManager
import math

from lattice_engine.dag.hashing import compute_params_hash
from lattice_engine.dag.models import DAGEdge, DAGNode, ResolvedDAG


def estimate_calendar_days_for_lookback(n: int) -> int:
    """Legacy bd→calendar-day heuristic (kept here for stale test fixtures)."""
    return 0 if n <= 0 else math.ceil(n * 1.6)
from lattice_engine.execution.context import LiveExecutionContext
from lattice_engine.execution.engine import ExecutionEngine
from lattice_engine.execution.errors import StaleDataError
from lattice_engine.workers.models import ComputeResult

from lattice_sdk.protocol import deserialize_series, serialize_series


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Fix "today" to a known weekday for deterministic tests
FIXED_TODAY = date(2025, 4, 7)  # Monday
FIXED_YESTERDAY = date(2025, 4, 4)  # Friday (last business day)

START = date(2025, 1, 1)
END = FIXED_TODAY  # range includes today


def _make_series(start: date, end: date, value: float = 1.0) -> pd.Series:
    idx = pd.bdate_range(start, end)
    return pd.Series(value, index=idx, dtype=float)


def _make_live_ctx(
    live_store: LiveDataStore | None = None,
    on_stale: str = "warn_and_use_eod",
    max_age_s: int = 600,
) -> LiveExecutionContext:
    store = live_store or LiveDataStore()
    staleness_mgr = StalenessManager(
        default=StalenessConfig(
            max_age=timedelta(seconds=max_age_s),
            on_stale=on_stale,
        ),
    )
    ctx = LiveExecutionContext(
        live_store=store,
        staleness_manager=staleness_mgr,
        market_timezone=ZoneInfo("America/New_York"),
    )
    return ctx


def _build_two_node_dag(
    start: date, end: date, lookback: int = 0
) -> ResolvedDAG:
    calc_hash = compute_params_hash({"source": "market_data:x"})
    core_hash = compute_params_hash({})
    calc_id = f"my_calc:{calc_hash}"
    core_id = f"market_data:x:{core_hash}"

    lb_days = estimate_calendar_days_for_lookback(lookback)

    calc_node = DAGNode(
        id=calc_id, calc_name="my_calc",
        resolved_params={"source": "market_data:x"},
        params_hash=calc_hash, calc_pack="test-pack",
        lookback=lookback, is_core_data=False,
        output_range=(start, end),
        input_range=(start - timedelta(days=lb_days), end),
    )
    core_node = DAGNode(
        id=core_id, calc_name="market_data:x",
        resolved_params={}, params_hash=core_hash,
        calc_pack="__core__", lookback=0, is_core_data=True,
        output_range=(start - timedelta(days=lb_days), end),
        input_range=(start - timedelta(days=lb_days), end),
    )

    return ResolvedDAG(
        nodes={core_id: core_node, calc_id: calc_node},
        edges=[DAGEdge(parent_id=calc_id, child_id=core_id, arg_name="data")],
        execution_order=[core_id, calc_id],
        root_node_id=calc_id,
    )


def _build_core_only_dag(
    start: date, end: date, source: str = "market_data:x"
) -> ResolvedDAG:
    core_hash = compute_params_hash({})
    core_id = f"{source}:{core_hash}"
    core_node = DAGNode(
        id=core_id, calc_name=source,
        resolved_params={}, params_hash=core_hash,
        calc_pack="__core__", lookback=0, is_core_data=True,
        output_range=(start, end), input_range=(start, end),
    )
    return ResolvedDAG(
        nodes={core_id: core_node},
        edges=[],
        execution_order=[core_id],
        root_node_id=core_id,
    )


def _mock_core_data(series: pd.Series | None = None) -> MagicMock:
    from lattice_engine.core.provider import FetchResult

    cd = MagicMock()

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


def _mock_worker_manager(return_series: pd.Series | None = None) -> MagicMock:
    async def dispatch(calc_name, request):
        series = return_series if return_series is not None else pd.Series(dtype=float)
        return ComputeResult.from_success(
            data=serialize_series(series),
            request_id=request.request_id,
        )

    wm = MagicMock()
    wm.dispatch = AsyncMock(side_effect=dispatch)
    return wm


def _identity_worker_manager() -> MagicMock:
    """Worker that returns first input as-is."""

    async def dispatch(calc_name, request):
        if request.inputs:
            first = deserialize_series(list(request.inputs.values())[0])
            return ComputeResult.from_success(
                data=serialize_series(first),
                request_id=request.request_id,
            )
        return ComputeResult.from_success(
            data=serialize_series(pd.Series(dtype=float)),
            request_id=request.request_id,
        )

    wm = MagicMock()
    wm.dispatch = AsyncMock(side_effect=dispatch)
    return wm


# ---------------------------------------------------------------------------
# Tests: Live core data
# ---------------------------------------------------------------------------


class TestLiveCoreData:
    """Live mode for core data leaf nodes."""

    @pytest.mark.asyncio
    async def test_fresh_live_data_returned(self, cache_store: CacheStore) -> None:
        """Today's fresh live injection is included in the output."""
        live_store = LiveDataStore()
        live_store.set("market_data:x", FIXED_TODAY, 99.5)

        live_ctx = _make_live_ctx(live_store=live_store)
        dag = _build_core_only_dag(START, END)

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=MagicMock(),
            core_data=_mock_core_data(),
            dag_resolver=MagicMock(resolve=MagicMock(return_value=dag)),
            live_ctx=live_ctx,
        )

        with patch.object(live_ctx, "today", return_value=FIXED_TODAY):
            result = await engine.execute(
                "market_data:x", {}, START, END, mode="live"
            )

        # Today's value should be the live-injected one
        today_val = result.data[result.data.index.date == FIXED_TODAY]
        assert len(today_val) == 1
        assert today_val.iloc[0] == 99.5

        # Metadata should show live source used
        assert result.metadata.mode == "live"
        assert "market_data:x" in result.metadata.live_sources

    @pytest.mark.asyncio
    async def test_no_live_data_skips_today(self, cache_store: CacheStore) -> None:
        """When no live injection exists, today is simply absent."""
        live_ctx = _make_live_ctx()
        dag = _build_core_only_dag(START, END)

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=MagicMock(),
            core_data=_mock_core_data(),
            dag_resolver=MagicMock(resolve=MagicMock(return_value=dag)),
            live_ctx=live_ctx,
        )

        with patch.object(live_ctx, "today", return_value=FIXED_TODAY):
            result = await engine.execute(
                "market_data:x", {}, START, END, mode="live"
            )

        # Today should NOT appear
        today_vals = result.data[result.data.index.date == FIXED_TODAY]
        assert len(today_vals) == 0

        # Historical data should still be present
        assert not result.data.empty

    @pytest.mark.asyncio
    async def test_historical_still_cached(self, cache_store: CacheStore) -> None:
        """Historical portion is cached even in live mode."""
        live_store = LiveDataStore()
        live_store.set("market_data:x", FIXED_TODAY, 42.0)
        live_ctx = _make_live_ctx(live_store=live_store)

        dag = _build_core_only_dag(START, END)
        core_data = _mock_core_data()

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=MagicMock(),
            core_data=core_data,
            dag_resolver=MagicMock(resolve=MagicMock(return_value=dag)),
            live_ctx=live_ctx,
        )

        with patch.object(live_ctx, "today", return_value=FIXED_TODAY):
            r1 = await engine.execute("market_data:x", {}, START, END, mode="live")

        first_call_count = core_data.fetch.call_count

        # Second request — historical should be mostly cached
        core_data.fetch.reset_mock()

        with patch.object(live_ctx, "today", return_value=FIXED_TODAY):
            r2 = await engine.execute("market_data:x", {}, START, END, mode="live")

        # On repeat, core_data.fetch should NOT be called for the bulk
        # historical range.  At most it's called for the weekend gap
        # between cached_to (last bday) and yesterday (calendar), which
        # returns empty.  The key assertion: the bulk historical data
        # comes from cache, not from re-fetch.
        for call_args in core_data.fetch.call_args_list:
            _, kwargs = call_args if call_args[0] else (None, call_args[1] if len(call_args) > 1 else {})
            args = call_args[0] if call_args[0] else ()
            # Any fetch call should be for dates after the original end
            if args:
                fetch_start = args[1]
                assert fetch_start >= FIXED_YESTERDAY


# ---------------------------------------------------------------------------
# Tests: Staleness
# ---------------------------------------------------------------------------


class TestStaleness:
    @pytest.mark.asyncio
    async def test_stale_with_error_raises(self, cache_store: CacheStore) -> None:
        """Stale live data + on_stale=error raises StaleDataError."""
        live_store = LiveDataStore()
        live_store.set("market_data:x", FIXED_TODAY, 50.0)
        # Backdate the injection time to make it stale
        key = live_store._key("market_data:x", FIXED_TODAY)
        live_store._data[key].injected_at = (
            datetime.now(timezone.utc) - timedelta(hours=1)
        )

        live_ctx = _make_live_ctx(live_store=live_store, on_stale="error", max_age_s=60)
        dag = _build_core_only_dag(START, END)

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=MagicMock(),
            core_data=_mock_core_data(),
            dag_resolver=MagicMock(resolve=MagicMock(return_value=dag)),
            live_ctx=live_ctx,
        )

        with patch.object(live_ctx, "today", return_value=FIXED_TODAY):
            with pytest.raises(StaleDataError, match="market_data:x"):
                await engine.execute(
                    "market_data:x", {}, START, END, mode="live"
                )

    @pytest.mark.asyncio
    async def test_stale_warn_falls_back_to_eod(
        self, cache_store: CacheStore
    ) -> None:
        """Stale live data + warn_and_use_eod falls back to EOD value."""
        live_store = LiveDataStore()
        live_store.set("market_data:x", FIXED_TODAY, 50.0)
        key = live_store._key("market_data:x", FIXED_TODAY)
        live_store._data[key].injected_at = (
            datetime.now(timezone.utc) - timedelta(hours=1)
        )

        live_ctx = _make_live_ctx(
            live_store=live_store, on_stale="warn_and_use_eod", max_age_s=60
        )

        # Inject an EOD value for today into the cache
        series_id = await cache_store.get_or_create_series(
            calc_name="market_data:x", params_hash="", params={}, calc_pack="__core__"
        )
        eod_series = pd.Series(
            [77.0], index=pd.DatetimeIndex([pd.Timestamp(FIXED_TODAY)])
        )
        await cache_store.write(series_id, eod_series)

        dag = _build_core_only_dag(START, END)

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=MagicMock(),
            core_data=_mock_core_data(),
            dag_resolver=MagicMock(resolve=MagicMock(return_value=dag)),
            live_ctx=live_ctx,
        )

        with patch.object(live_ctx, "today", return_value=FIXED_TODAY):
            result = await engine.execute(
                "market_data:x", {}, START, END, mode="live"
            )

        # Should get the EOD value (77.0), not the stale live (50.0)
        today_val = result.data[result.data.index.date == FIXED_TODAY]
        assert len(today_val) == 1
        assert today_val.iloc[0] == 77.0

        # Metadata should have stale warning
        assert len(result.metadata.stale_warnings) > 0
        assert "stale" in result.metadata.stale_warnings[0].lower()

    @pytest.mark.asyncio
    async def test_stale_warn_no_eod_skips_today(
        self, cache_store: CacheStore
    ) -> None:
        """Stale live + warn_and_use_eod + no EOD → today skipped."""
        live_store = LiveDataStore()
        live_store.set("market_data:x", FIXED_TODAY, 50.0)
        key = live_store._key("market_data:x", FIXED_TODAY)
        live_store._data[key].injected_at = (
            datetime.now(timezone.utc) - timedelta(hours=1)
        )

        live_ctx = _make_live_ctx(
            live_store=live_store, on_stale="warn_and_use_eod", max_age_s=60
        )
        dag = _build_core_only_dag(START, END)

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=MagicMock(),
            core_data=_mock_core_data(),
            dag_resolver=MagicMock(resolve=MagicMock(return_value=dag)),
            live_ctx=live_ctx,
        )

        with patch.object(live_ctx, "today", return_value=FIXED_TODAY):
            result = await engine.execute(
                "market_data:x", {}, START, END, mode="live"
            )

        # Today should be skipped — no data
        today_val = result.data[result.data.index.date == FIXED_TODAY]
        assert len(today_val) == 0

        # But historical should still be present
        assert not result.data.empty


# ---------------------------------------------------------------------------
# Tests: Live calc nodes
# ---------------------------------------------------------------------------


class TestLiveCalcNode:
    @pytest.mark.asyncio
    async def test_today_computed_fresh(self, cache_store: CacheStore) -> None:
        """Calc node computes today fresh using live upstream data."""
        live_store = LiveDataStore()
        live_store.set("market_data:x", FIXED_TODAY, 100.0)

        live_ctx = _make_live_ctx(live_store=live_store)
        dag = _build_two_node_dag(START, END)
        wm = _identity_worker_manager()

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=wm,
            core_data=_mock_core_data(),
            dag_resolver=MagicMock(resolve=MagicMock(return_value=dag)),
            live_ctx=live_ctx,
        )

        with patch.object(live_ctx, "today", return_value=FIXED_TODAY):
            result = await engine.execute(
                "my_calc", {"source": "market_data:x"}, START, END, mode="live"
            )

        # Today should be in the result
        today_val = result.data[result.data.index.date == FIXED_TODAY]
        assert len(today_val) == 1

    @pytest.mark.asyncio
    async def test_today_not_cached(self, cache_store: CacheStore) -> None:
        """Today's value from live mode must NOT be in the cache."""
        live_store = LiveDataStore()
        live_store.set("market_data:x", FIXED_TODAY, 100.0)

        live_ctx = _make_live_ctx(live_store=live_store)
        dag = _build_two_node_dag(START, END)
        wm = _identity_worker_manager()

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=wm,
            core_data=_mock_core_data(),
            dag_resolver=MagicMock(resolve=MagicMock(return_value=dag)),
            live_ctx=live_ctx,
        )

        with patch.object(live_ctx, "today", return_value=FIXED_TODAY):
            await engine.execute(
                "my_calc", {"source": "market_data:x"}, START, END, mode="live"
            )

        # Check the cache for the calc node — today should NOT be cached
        calc_hash = compute_params_hash({"source": "market_data:x"})
        series_id = await cache_store.get_or_create_series(
            calc_name="my_calc", params_hash=calc_hash,
            params={"source": "market_data:x"}, calc_pack="test-pack",
        )
        cached = await cache_store.read(series_id, FIXED_TODAY, FIXED_TODAY)
        assert cached is None or cached.empty

    @pytest.mark.asyncio
    async def test_historical_cached_after_live(
        self, cache_store: CacheStore
    ) -> None:
        """Historical portion IS cached after a live-mode request."""
        live_store = LiveDataStore()
        live_store.set("market_data:x", FIXED_TODAY, 100.0)

        live_ctx = _make_live_ctx(live_store=live_store)
        dag = _build_two_node_dag(START, END)
        wm = _identity_worker_manager()

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=wm,
            core_data=_mock_core_data(),
            dag_resolver=MagicMock(resolve=MagicMock(return_value=dag)),
            live_ctx=live_ctx,
        )

        with patch.object(live_ctx, "today", return_value=FIXED_TODAY):
            await engine.execute(
                "my_calc", {"source": "market_data:x"}, START, END, mode="live"
            )

        # Historical portion should be cached
        calc_hash = compute_params_hash({"source": "market_data:x"})
        series_id = await cache_store.get_or_create_series(
            calc_name="my_calc", params_hash=calc_hash,
            params={"source": "market_data:x"}, calc_pack="test-pack",
        )
        cached = await cache_store.read(
            series_id, START, FIXED_YESTERDAY
        )
        assert cached is not None and not cached.empty

    @pytest.mark.asyncio
    async def test_end_before_today_is_same_as_eod(
        self, cache_store: CacheStore
    ) -> None:
        """If end_date < today, live mode behaves identically to EOD."""
        live_ctx = _make_live_ctx()
        end_historical = date(2025, 3, 31)
        dag = _build_two_node_dag(START, end_historical)
        wm = _identity_worker_manager()

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=wm,
            core_data=_mock_core_data(),
            dag_resolver=MagicMock(resolve=MagicMock(return_value=dag)),
            live_ctx=live_ctx,
        )

        with patch.object(live_ctx, "today", return_value=FIXED_TODAY):
            result = await engine.execute(
                "my_calc", {"source": "market_data:x"},
                START, end_historical, mode="live",
            )

        assert not result.data.empty
        # All dates should be <= end_historical
        assert all(d <= end_historical for d in result.data.index.date)


# ---------------------------------------------------------------------------
# Tests: EOD cutover in live mode
# ---------------------------------------------------------------------------


class TestEodCutoverLive:
    @pytest.mark.asyncio
    async def test_eod_cutover_uses_cached_value(
        self, cache_store: CacheStore
    ) -> None:
        """After EOD injection, live mode uses the cached EOD value."""
        live_store = LiveDataStore()
        live_ctx = _make_live_ctx(live_store=live_store)

        # Inject EOD value for today directly into cache
        series_id = await cache_store.get_or_create_series(
            calc_name="market_data:x", params_hash="", params={},
            calc_pack="__core__",
        )
        eod_series = pd.Series(
            [88.0], index=pd.DatetimeIndex([pd.Timestamp(FIXED_TODAY)])
        )
        await cache_store.write(series_id, eod_series)

        # No live data (simulates cutover: inject_eod cleared live store)
        dag = _build_core_only_dag(START, END)

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=MagicMock(),
            core_data=_mock_core_data(),
            dag_resolver=MagicMock(resolve=MagicMock(return_value=dag)),
            live_ctx=live_ctx,
        )

        with patch.object(live_ctx, "today", return_value=FIXED_TODAY):
            result = await engine.execute(
                "market_data:x", {}, START, END, mode="live"
            )

        today_val = result.data[result.data.index.date == FIXED_TODAY]
        assert len(today_val) == 1
        assert today_val.iloc[0] == 88.0

        # Should be marked as EOD fallback
        assert "market_data:x" in result.metadata.eod_fallback_sources


# ---------------------------------------------------------------------------
# Tests: Composed live chain
# ---------------------------------------------------------------------------


class TestComposedLiveChain:
    @pytest.mark.asyncio
    async def test_three_node_live_chain(self, cache_store: CacheStore) -> None:
        """Multi-node chain: all nodes handle today via live mode."""
        live_store = LiveDataStore()
        live_store.set("market_data:x", FIXED_TODAY, 200.0)
        live_ctx = _make_live_ctx(live_store=live_store)

        # 3-node chain: core -> intermediate -> root
        core_hash = compute_params_hash({})
        inter_hash = compute_params_hash({"source": "market_data:x"})
        root_hash = compute_params_hash({
            "source": {"calc": "intermediate", "params": {"source": "market_data:x"}},
        })

        core_id = f"market_data:x:{core_hash}"
        inter_id = f"intermediate:{inter_hash}"
        root_id = f"root_calc:{root_hash}"

        core_node = DAGNode(
            id=core_id, calc_name="market_data:x",
            resolved_params={}, params_hash=core_hash,
            calc_pack="__core__", lookback=0, is_core_data=True,
            output_range=(START, END), input_range=(START, END),
        )
        inter_node = DAGNode(
            id=inter_id, calc_name="intermediate",
            resolved_params={"source": "market_data:x"},
            params_hash=inter_hash, calc_pack="pack-a",
            lookback=0, is_core_data=False,
            output_range=(START, END), input_range=(START, END),
        )
        root_node = DAGNode(
            id=root_id, calc_name="root_calc",
            resolved_params={"source": {"calc": "intermediate", "params": {"source": "market_data:x"}}},
            params_hash=root_hash, calc_pack="pack-b",
            lookback=0, is_core_data=False,
            output_range=(START, END), input_range=(START, END),
        )

        dag = ResolvedDAG(
            nodes={core_id: core_node, inter_id: inter_node, root_id: root_node},
            edges=[
                DAGEdge(parent_id=root_id, child_id=inter_id, arg_name="data"),
                DAGEdge(parent_id=inter_id, child_id=core_id, arg_name="data"),
            ],
            execution_order=[core_id, inter_id, root_id],
            root_node_id=root_id,
        )

        wm = _identity_worker_manager()

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=wm,
            core_data=_mock_core_data(),
            dag_resolver=MagicMock(resolve=MagicMock(return_value=dag)),
            live_ctx=live_ctx,
        )

        with patch.object(live_ctx, "today", return_value=FIXED_TODAY):
            result = await engine.execute(
                "root_calc", {}, START, END, mode="live"
            )

        # Today should be present in the final output
        today_val = result.data[result.data.index.date == FIXED_TODAY]
        assert len(today_val) == 1

        # Both intermediate and root should have been dispatched
        assert wm.dispatch.call_count >= 2
