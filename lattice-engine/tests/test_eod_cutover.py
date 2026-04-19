"""Tests for EOD cutover behavior in live mode context.

Verifies that once an EOD injection occurs for today, subsequent
live-mode requests use the cached EOD value, and the live store
entry is cleared.
"""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import pytest_asyncio

from lattice_engine.cache.store import CacheStore
from lattice_engine.core.injection import DataInjectionService
from lattice_engine.core.live_store import LiveDataStore
from lattice_engine.core.provider import FetchResult
from lattice_engine.core.staleness import StalenessConfig, StalenessManager
from lattice_engine.dag.hashing import compute_params_hash
from lattice_engine.dag.models import DAGNode, ResolvedDAG
from lattice_engine.execution.context import LiveExecutionContext
from lattice_engine.execution.engine import ExecutionEngine


FIXED_TODAY = date(2025, 4, 7)
START = date(2025, 1, 1)
END = FIXED_TODAY


def _make_live_ctx(live_store: LiveDataStore) -> LiveExecutionContext:
    return LiveExecutionContext(
        live_store=live_store,
        staleness_manager=StalenessManager(
            default=StalenessConfig(
                max_age=timedelta(seconds=600),
                on_stale="warn_and_use_eod",
            ),
        ),
        market_timezone=ZoneInfo("America/New_York"),
    )


def _build_core_only_dag(start: date, end: date) -> ResolvedDAG:
    core_hash = compute_params_hash({})
    core_id = f"market_data:x:{core_hash}"
    core_node = DAGNode(
        id=core_id, calc_name="market_data:x",
        resolved_params={}, params_hash=core_hash,
        calc_pack="__core__", lookback=0, is_core_data=True,
        output_range=(start, end), input_range=(start, end),
    )
    return ResolvedDAG(
        nodes={core_id: core_node},
        edges=[], execution_order=[core_id], root_node_id=core_id,
    )


class TestEodCutoverFlow:
    """Full cutover scenario using the same LiveDataStore instance."""

    @pytest.mark.asyncio
    async def test_live_then_eod_cutover(self, cache_store: CacheStore) -> None:
        """
        1. Inject live data → live request returns live value.
        2. Inject EOD data → live store cleared, cache populated.
        3. Live request returns EOD value (not live).
        """
        live_store = LiveDataStore()
        live_ctx = _make_live_ctx(live_store)

        # Setup: core data mock that returns historical
        core_data = MagicMock()
        def _fetch(src, s, e):
            series = pd.Series(1.0, index=pd.bdate_range(s, e), dtype=float)
            vintages = {idx.date(): idx.date() for idx in series.index}
            return FetchResult(data=series, vintages=vintages)
        core_data.fetch = AsyncMock(side_effect=_fetch)
        core_data.is_core_data.return_value = True
        core_data.resolve = MagicMock(
            return_value=("market_data", "x")
        )

        dag = _build_core_only_dag(START, END)
        resolver = MagicMock(resolve=MagicMock(return_value=dag))

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=MagicMock(),
            core_data=core_data,
            dag_resolver=resolver,
            live_ctx=live_ctx,
        )

        injection = DataInjectionService(cache_store, live_store, core_data)

        # Step 1: inject live data
        await injection.inject_live("market_data:x", FIXED_TODAY, 150.0)

        with patch.object(live_ctx, "today", return_value=FIXED_TODAY):
            r1 = await engine.execute(
                "market_data:x", {}, START, END, mode="live"
            )

        today_v1 = r1.data[r1.data.index.date == FIXED_TODAY]
        assert len(today_v1) == 1
        assert today_v1.iloc[0] == 150.0  # live value

        # Step 2: EOD cutover — inject EOD, which clears live store
        await injection.inject_eod("market_data:x", FIXED_TODAY, 149.0)

        # Verify live store is cleared
        assert live_store.get("market_data:x", FIXED_TODAY) is None

        # Step 3: live request now returns EOD value
        with patch.object(live_ctx, "today", return_value=FIXED_TODAY):
            r2 = await engine.execute(
                "market_data:x", {}, START, END, mode="live"
            )

        today_v2 = r2.data[r2.data.index.date == FIXED_TODAY]
        assert len(today_v2) == 1
        assert today_v2.iloc[0] == 149.0  # EOD value

    @pytest.mark.asyncio
    async def test_no_stale_warning_after_cutover(
        self, cache_store: CacheStore
    ) -> None:
        """After EOD cutover, there should be no stale warnings."""
        live_store = LiveDataStore()
        live_ctx = _make_live_ctx(live_store)

        core_data = MagicMock()
        def _fetch(src, s, e):
            series = pd.Series(1.0, index=pd.bdate_range(s, e), dtype=float)
            vintages = {idx.date(): idx.date() for idx in series.index}
            return FetchResult(data=series, vintages=vintages)
        core_data.fetch = AsyncMock(side_effect=_fetch)
        core_data.is_core_data.return_value = True
        core_data.resolve = MagicMock(return_value=("market_data", "x"))

        injection = DataInjectionService(cache_store, live_store, core_data)

        # EOD cutover directly (no live data first)
        await injection.inject_eod("market_data:x", FIXED_TODAY, 100.0)

        dag = _build_core_only_dag(START, END)

        engine = ExecutionEngine(
            cache=cache_store,
            worker_manager=MagicMock(),
            core_data=core_data,
            dag_resolver=MagicMock(resolve=MagicMock(return_value=dag)),
            live_ctx=live_ctx,
        )

        with patch.object(live_ctx, "today", return_value=FIXED_TODAY):
            result = await engine.execute(
                "market_data:x", {}, START, END, mode="live"
            )

        assert len(result.metadata.stale_warnings) == 0
