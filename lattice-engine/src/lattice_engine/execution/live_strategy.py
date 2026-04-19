"""LiveStrategy — live execution mode.

Historical dates are served from cache (identical to EOD).  Today's
value is computed fresh using the most recent live injection and is
**never** cached.  Staleness thresholds govern what happens when live
data is missing or too old.
"""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from lattice_engine.cache.revision_log import RevisionLog
from lattice_engine.cache.store import CacheStatus, CacheStore
from lattice_engine.cache.watermark import WatermarkStore
from lattice_engine.calendars import CalendarRegistry
from lattice_engine.core.registry import CoreDataRegistry
from lattice_engine.dag.lookback import expand_backwards
from lattice_engine.dag.models import DAGNode, ResolvedDAG
from lattice_engine.execution.context import LiveExecutionContext
from lattice_engine.execution.errors import StaleDataError
from lattice_engine.execution.models import NodeComputationLog
from lattice_engine.execution.strategy import ExecutionStrategy
from lattice_engine.workers.manager import WorkerManager


class LiveStrategy(ExecutionStrategy):
    """Live mode: historical from cache, today computed fresh."""

    def __init__(
        self,
        cache: CacheStore,
        workers: WorkerManager,
        core_data: CoreDataRegistry,
        live_ctx: LiveExecutionContext,
        watermark_store: WatermarkStore | None = None,
        revision_log: RevisionLog | None = None,
        calendars: CalendarRegistry | None = None,
    ) -> None:
        super().__init__(
            cache, workers, core_data, watermark_store, revision_log,
            calendars=calendars,
        )
        self._live_ctx = live_ctx

    # ------------------------------------------------------------------
    # Core data nodes
    # ------------------------------------------------------------------

    async def process_core_data_node(
        self,
        node: DAGNode,
        node_outputs: dict[str, pd.Series],
        as_of: date | None = None,
    ) -> NodeComputationLog:
        start_time = time.monotonic()
        assert node.input_range is not None
        assert node.output_range is not None

        today = self._live_ctx.today()
        includes_today = node.input_range[0] <= today <= node.input_range[1]

        # -- Historical portion (from cache, identical to EOD) --
        yesterday = today - timedelta(days=1)
        hist_status = CacheStatus.FULL_HIT
        hist_computed = 0

        if node.input_range[0] <= yesterday:
            hist_end = min(yesterday, node.input_range[1])
            historical, hist_status, hist_computed = (
                await self._process_historical_core_data_range(
                    node, node.input_range[0], hist_end
                )
            )
        else:
            historical = pd.Series(dtype=float)

        # -- Today's value from live store --
        today_series = pd.Series(dtype=float)
        live_source_used = False
        stale_warning: str | None = None
        eod_fallback = False

        if includes_today:
            today_series, live_source_used, stale_warning, eod_fallback = (
                await self._resolve_today_core_data(node.calc_name, today)
            )

        # -- Combine --
        combined = _concat_series(historical, today_series)
        output = self._trim_to_range(
            combined, node.output_range[0], node.output_range[1]
        )
        node_outputs[node.id] = output

        elapsed = (time.monotonic() - start_time) * 1000
        return NodeComputationLog(
            node_id=node.id,
            calc_name=node.calc_name,
            cache_status=hist_status,
            computed=hist_status != CacheStatus.FULL_HIT or not today_series.empty,
            computation_time_ms=elapsed,
            dispatches=0,
            cached_points_read=len(output) - hist_computed - len(today_series),
            computed_points=hist_computed + len(today_series),
            live_source_used=live_source_used,
            stale_warning=stale_warning,
            eod_fallback=eod_fallback,
        )

    # ------------------------------------------------------------------
    # Calc nodes
    # ------------------------------------------------------------------

    async def process_calc_node(
        self,
        node: DAGNode,
        dag: ResolvedDAG,
        node_outputs: dict[str, pd.Series],
        as_of: date | None = None,
    ) -> NodeComputationLog:
        # Live mode + as_of is rejected at engine level. Defensive assert.
        assert as_of is None, "LiveStrategy does not accept as_of"
        assert node.output_range is not None
        assert node.input_range is not None

        today = self._live_ctx.today()
        includes_today = node.output_range[0] <= today <= node.output_range[1]

        if not includes_today:
            # Entirely historical — identical to EOD
            return await self._process_fully_historical_calc_node(
                node, dag, node_outputs
            )

        start_time = time.monotonic()
        yesterday = today - timedelta(days=1)

        series_id = await self._cache.get_or_create_series(
            calc_name=node.calc_name,
            params_hash=node.params_hash,
            params=node.resolved_params,
            calc_pack=node.calc_pack,
            frequency=node.frequency,
        )

        # 1. Historical portion (cached, same as EOD)
        historical = pd.Series(dtype=float)
        hist_dispatches = 0
        hist_computed = 0
        hist_dates: list[date] = []

        if node.output_range[0] <= yesterday:
            historical, _, hist_dispatches, hist_computed, hist_dates = (
                await self._process_historical_calc_range(
                    node, dag, node_outputs, series_id,
                    node.output_range[0], yesterday,
                )
            )

        # 2. Today — compute fresh, do NOT cache
        calendar = self._calendar_for(node)
        expanded = expand_backwards(
            today, node.lookback, node.frequency, calendar,
        )
        compute_start = max(expanded, node.input_range[0])
        today_result = await self._dispatch_to_worker(
            node, dag, node_outputs, compute_start, today
        )
        today_value = self._trim_to_range(today_result, today, today)

        # 3. Combine
        combined = _concat_series(historical, today_value)
        node_outputs[node.id] = combined

        elapsed = (time.monotonic() - start_time) * 1000
        return NodeComputationLog(
            node_id=node.id,
            calc_name=node.calc_name,
            cache_status=CacheStatus.PARTIAL,
            computed=True,
            computation_time_ms=elapsed,
            dispatches=hist_dispatches + 1,  # +1 for today
            cached_points_read=len(historical) - hist_computed,
            computed_points=hist_computed + len(today_value),
            computed_dates=hist_dates + self._extract_dates(today_value),
        )

    # ------------------------------------------------------------------
    # Today's core data resolution with staleness
    # ------------------------------------------------------------------

    async def _resolve_today_core_data(
        self, source: str, today: date,
    ) -> tuple[pd.Series, bool, str | None, bool]:
        """Resolve today's core data point from live store.

        Returns ``(series, live_source_used, stale_warning, eod_fallback)``.
        *series* may be empty if no data is available for today.
        """
        live_point = self._live_ctx.live_store.get(source, today)

        if live_point is not None:
            age = datetime.now(timezone.utc) - live_point.injected_at
            config = self._live_ctx.staleness_manager.get_config(source)

            if age <= config.max_age:
                # Fresh live data
                series = pd.Series(
                    [live_point.value],
                    index=pd.DatetimeIndex([pd.Timestamp(today)]),
                )
                return series, True, None, False

            # Stale live data
            if config.on_stale == "error":
                raise StaleDataError(
                    source,
                    f"Live data for {source} is {age.total_seconds():.0f}s old "
                    f"(max: {config.max_age.total_seconds():.0f}s)",
                )

            # warn_and_use_eod: fall back to EOD for today
            eod_value = await self._try_eod_for_today(source, today)
            if eod_value is not None:
                warning = (
                    f"{source}: stale ({age.total_seconds():.0f}s), "
                    f"using EOD"
                )
                return eod_value, False, warning, True

            # No EOD either — skip today (sparse series)
            warning = f"{source}: stale ({age.total_seconds():.0f}s), no EOD fallback"
            return pd.Series(dtype=float), False, warning, False

        # No live data at all — try EOD (covers cutover + weekends)
        eod_value = await self._try_eod_for_today(source, today)
        if eod_value is not None:
            return eod_value, False, None, True

        # No data for today at all — skip silently
        return pd.Series(dtype=float), False, None, False

    async def _try_eod_for_today(
        self, source: str, today: date,
    ) -> pd.Series | None:
        """Check if EOD data exists in cache for today."""
        # Read-only probe — never create the series row here, which would
        # freeze the frequency to 'D' before the real producer shows up.
        series_id = await self._cache.get_series_id(
            calc_name=source, params_hash="",
        )
        if series_id is None:
            return None
        cached = await self._cache.read(series_id, today, today)
        if cached is not None and not cached.empty:
            return cached
        return None


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _concat_series(a: pd.Series, b: pd.Series) -> pd.Series:
    """Concatenate two series, handling empties gracefully."""
    if a.empty and b.empty:
        return pd.Series(dtype=float)
    if a.empty:
        return b
    if b.empty:
        return a
    return pd.concat([a, b]).sort_index()
