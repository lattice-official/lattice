"""ExecutionStrategy — abstract base for EOD and live execution modes.

Shared utilities (worker dispatch, gap computation, input gathering,
trimming) live here so both ``EodStrategy`` and ``LiveStrategy`` can
reuse them without duplication.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from datetime import date, datetime, timedelta, timezone
from typing import Any

import pandas as pd

from lattice_engine.cache.revision_log import RevisionLog
from lattice_engine.cache.store import CacheStatus, CacheStore
from lattice_engine.cache.watermark import WatermarkStore
from lattice_engine.calendars import CalendarRegistry, DEFAULT_CALENDAR
from lattice_engine.core.registry import CoreDataRegistry
from lattice_engine.dag.lookback import expand_backwards
from lattice_engine.dag.models import DAGNode, ResolvedDAG
from lattice_engine.execution.alignment import apply_alignment
from lattice_engine.execution.errors import (
    ComputationError,
    CoreDataFetchError,
)
from lattice_engine.execution.models import NodeComputationLog
from lattice_engine.execution.vintage import (
    build_vintage_entries_for_output,
    collect_upstream_sources,
)
from lattice_engine.workers.manager import WorkerManager
from lattice_engine.workers.models import ComputeRequest
from lattice_sdk.protocol import deserialize_series, serialize_series


class ExecutionStrategy(ABC):
    """Base class for execution-mode strategies.

    Subclasses implement ``process_core_data_node`` and
    ``process_calc_node``.  All shared mechanics (worker dispatch,
    cache gap computation, input gathering, alignment) are inherited.
    """

    def __init__(
        self,
        cache: CacheStore,
        workers: WorkerManager,
        core_data: CoreDataRegistry,
        watermark_store: WatermarkStore | None = None,
        revision_log: RevisionLog | None = None,
        calendars: CalendarRegistry | None = None,
    ) -> None:
        self._cache = cache
        self._workers = workers
        self._core_data = core_data
        self._watermarks = watermark_store
        self._revision_log = revision_log
        self._calendars = calendars

    def _calendar_for(self, node: DAGNode) -> Any:
        """Return the calendar to use when walking dates for *node*."""
        if self._calendars is not None:
            return self._calendars.get(DEFAULT_CALENDAR)
        from datetime import date as _date
        from lattice_engine.calendars import BusinessDayCalendar
        if node.output_range is not None:
            start_year = node.output_range[0].year - 10
            end_year = node.output_range[1].year + 10
        else:
            start_year, end_year = 1990, 2060
        return BusinessDayCalendar.from_holidays(
            name="__synthetic__",
            holidays=set(),
            start=_date(start_year, 1, 1),
            end=_date(end_year, 12, 31),
        )

    # ------------------------------------------------------------------
    # Abstract interface — one method per node kind
    # ------------------------------------------------------------------

    @abstractmethod
    async def process_core_data_node(
        self,
        node: DAGNode,
        node_outputs: dict[str, pd.Series],
        as_of: date | None = None,
    ) -> NodeComputationLog:
        """Process a core data leaf node."""

    @abstractmethod
    async def process_calc_node(
        self,
        node: DAGNode,
        dag: ResolvedDAG,
        node_outputs: dict[str, pd.Series],
        as_of: date | None = None,
    ) -> NodeComputationLog:
        """Process a calculated (non-leaf) node."""

    # ------------------------------------------------------------------
    # Shared historical processing helpers
    # ------------------------------------------------------------------

    async def _process_historical_core_data_range(
        self,
        node: DAGNode,
        fetch_start: date,
        fetch_end: date,
        as_of: date | None = None,
    ) -> tuple[pd.Series, CacheStatus, int]:
        """Fetch core data for ``[fetch_start, fetch_end]``, caching gaps.

        When ``as_of`` is supplied, the provider is asked for a point-in-
        time view and the cache is keyed on the PIT ``calc_series`` row
        so results are immutable and isolated from the latest-tracking
        series.

        Returns ``(series, cache_status, computed_points)``.
        Does **not** write to ``node_outputs``.
        """
        series_id = await self._cache.get_or_create_series(
            calc_name=node.calc_name,
            params_hash=node.params_hash,
            params={},
            calc_pack="__core__",
            as_of=as_of,
            frequency=node.frequency,
        )

        gap = await self._cache.detect_gaps(
            series_id, fetch_start, fetch_end,
            calendar=self._calendar_for(node),
        )

        computed_points = 0
        if gap.status != CacheStatus.FULL_HIT:
            ranges_to_fetch: list[tuple[date, date]] = []
            if gap.status == CacheStatus.FULL_MISS:
                ranges_to_fetch.append((fetch_start, fetch_end))
            else:  # PARTIAL
                if gap.gap_before:
                    ranges_to_fetch.append(gap.gap_before)
                if gap.gap_after:
                    ranges_to_fetch.append(gap.gap_after)

            for r_start, r_end in ranges_to_fetch:
                try:
                    result = await self._core_data.fetch(
                        node.calc_name, r_start, r_end, as_of=as_of,
                    )
                except Exception as exc:
                    raise CoreDataFetchError(node.calc_name, exc) from exc
                if not result.data.empty:
                    await self._cache.write(series_id, result.data)
                    # Record per-obs vintage so downstream calcs can join
                    # against these rows when computing input_vintages.
                    #
                    # NOTE: we do NOT call ``WatermarkStore.record_vintage_event``
                    # here. The authoritative revision-event recorder is the
                    # injection service (or, in a future Snowflake setup, the
                    # webhook). Re-fetching data we already know about would
                    # double-count revision events.
                    if result.vintages:
                        vintage_entries = [{
                            "date": obs,
                            "source": node.calc_name,
                            "knowledge_date": kd,
                            "min_obs": obs,
                            "max_obs": obs,
                        } for obs, kd in result.vintages.items()]
                        await self._cache.write_vintage_entries(
                            series_id, vintage_entries,
                        )
                    computed_points += len(result.data)

        # Read full range from cache
        cached = await self._cache.read(series_id, fetch_start, fetch_end)
        series = cached if cached is not None else pd.Series(dtype=float)
        return series, gap.status, computed_points

    # ------------------------------------------------------------------
    # L4b staleness pre-pass + vintage write helpers
    # ------------------------------------------------------------------

    async def _refresh_stale_calc_data(
        self,
        node: DAGNode,
        dag: ResolvedDAG,
        node_outputs: dict[str, pd.Series],
        series_id: int,
        output_start: date,
        output_end: date,
        as_of: date | None,
    ) -> list[date]:
        """Find calc dates invalidated by recent upstream revisions and refresh them.

        Runs before gap detection. For PIT series (``as_of is not None``)
        this is a no-op — PIT rows are immutable. For latest-tracking
        series, we:

        1. Ask the cache: which cached dates in ``[output_start, output_end]``
           have per-source vintage windows overlapping a revision event
           newer than this series' checkpoint?
        2. If none: advance checkpoints to now and return.
        3. Else: recompute the stale range (gap_start .. gap_end, expanded
           by lookback for inputs) via the worker, upsert calc_data, upsert
           refreshed ``calc_data_vintage`` entries, advance checkpoints.
        """
        if as_of is not None or self._revision_log is None or self._watermarks is None:
            return []

        stale_dates = await self._cache.find_stale_dates_l4b(
            series_id, output_start, output_end,
        )
        upstream_sources = collect_upstream_sources(dag, node.id)

        if not stale_dates:
            # Even if nothing stale, advance checkpoints so the next read
            # doesn't re-evaluate the same event set.
            await self._advance_checkpoints(series_id, upstream_sources)
            return []

        gap_start = min(stale_dates)
        gap_end = max(stale_dates)
        calendar = self._calendar_for(node)
        prefix_start = expand_backwards(
            gap_start, node.lookback, node.frequency, calendar,
        )

        # Recompute the stale range + lookback prefix for inputs.
        result = await self._dispatch_to_worker(
            node, dag, node_outputs, prefix_start, gap_end,
        )

        # Trim to stale date set (upsert only what we actually refreshed).
        stale_set = set(stale_dates)
        refreshed = result[[ts.date() in stale_set for ts in result.index]]
        if not refreshed.empty:
            await self._cache.write(series_id, refreshed)
            vintage_entries = await self._build_vintage_entries(
                node, dag, refreshed, as_of=None,
            )
            await self._cache.write_vintage_entries(series_id, vintage_entries)

        # Advance per-source checkpoints to now.
        await self._advance_checkpoints(series_id, upstream_sources)
        return stale_dates

    async def _advance_checkpoints(
        self, series_id: int, sources: list[str],
    ) -> None:
        """Advance per-source revision checkpoint for this series to now."""
        if self._revision_log is None:
            return
        now = datetime.now(timezone.utc)
        for source in sources:
            await self._revision_log.advance_checkpoint(series_id, source, now)

    async def _build_vintage_entries(
        self,
        node: DAGNode,
        dag: ResolvedDAG,
        output: pd.Series,
        as_of: date | None,
    ) -> list[dict[str, Any]]:
        """Derive per-(output_date, source) vintage rows for a freshly-computed
        calc output.

        For each upstream leaf source, reads that source's
        ``calc_data_vintage`` rows (via CacheStore) over the compute
        range, then lets
        :func:`execution.vintage.build_vintage_entries_for_output` emit
        the per-output-date vintages.
        """
        if output.empty:
            return []

        upstream_sources = collect_upstream_sources(dag, node.id)
        if not upstream_sources:
            return []

        output_dates = [
            idx.date() if hasattr(idx, "date") else idx
            for idx in output.index
        ]
        min_d = min(output_dates)
        max_d = max(output_dates)
        calendar = self._calendar_for(node)
        prefix_start = expand_backwards(
            min_d, node.lookback, node.frequency, calendar,
        )
        lookback_cal_days = (min_d - prefix_start).days

        source_kds: dict[str, dict[date, date]] = {}
        for source in upstream_sources:
            series_id = await self._cache.get_series_id(
                calc_name=source, params_hash="", as_of=as_of,
            )
            if series_id is None:
                continue
            vintages = await self._cache.read_vintages(
                series_id,
                prefix_start,
                max_d,
            )
            source_kds[source] = {
                v["date"]: v["knowledge_date"] for v in vintages
                if v["source"] == source
            }

        return build_vintage_entries_for_output(
            output_dates, source_kds, lookback_cal_days,
        )

    # ------------------------------------------------------------------
    # Historical calc range processing
    # ------------------------------------------------------------------

    async def _process_historical_calc_range(
        self,
        node: DAGNode,
        dag: ResolvedDAG,
        node_outputs: dict[str, pd.Series],
        series_id: int,
        output_start: date,
        output_end: date,
        as_of: date | None = None,
    ) -> tuple[pd.Series, CacheStatus, int, int, list[date]]:
        """Gap-detect, compute, and cache for ``[output_start, output_end]``.

        For ``FULL_MISS`` the compute range is derived from *output_start*
        and *output_end* (not from ``node.input_range``), so callers can
        restrict to a historical sub-range without wasting work.

        When ``as_of is None`` (latest-tracking), runs the L4b staleness
        pre-pass before gap detection to catch upstream revisions.

        Returns ``(series, cache_status, dispatches, computed_points,
        computed_dates)``.  Does **not** write to ``node_outputs``.
        """
        # Staleness pre-pass: refresh any calc dates whose per-source vintage
        # window overlaps a revision event newer than this series' checkpoint.
        await self._refresh_stale_calc_data(
            node, dag, node_outputs, series_id,
            output_start, output_end, as_of,
        )

        gap = await self._cache.detect_gaps(
            series_id, output_start, output_end,
            calendar=self._calendar_for(node),
        )

        if gap.status == CacheStatus.FULL_HIT:
            cached = await self._cache.read(
                series_id, output_start, output_end
            )
            series = cached if cached is not None else pd.Series(dtype=float)
            return series, CacheStatus.FULL_HIT, 0, 0, []

        dispatches = 0
        computed_points = 0
        computed_dates: list[date] = []

        if gap.status == CacheStatus.FULL_MISS:
            # Compute range: expand output_start by lookback, clamp to input_range
            assert node.input_range is not None
            calendar = self._calendar_for(node)
            expanded = expand_backwards(
                output_start, node.lookback, node.frequency, calendar,
            )
            compute_start = max(expanded, node.input_range[0])

            result = await self._dispatch_to_worker(
                node, dag, node_outputs, compute_start, output_end
            )
            cacheable = self._trim_to_range(
                result, output_start, output_end
            )
            if not cacheable.empty:
                await self._cache.write(series_id, cacheable)
                vintage_entries = await self._build_vintage_entries(
                    node, dag, cacheable, as_of,
                )
                await self._cache.write_vintage_entries(series_id, vintage_entries)
                computed_dates = self._extract_dates(cacheable)
            computed_points = len(cacheable)
            dispatches = 1

        else:
            # PARTIAL — one or two gaps
            if gap.gap_before:
                pts, dates = await self._compute_gap(
                    node, dag, node_outputs, series_id,
                    gap.gap_before[0], gap.gap_before[1],
                    as_of=as_of,
                )
                computed_points += pts
                computed_dates.extend(dates)
                dispatches += 1

            if gap.gap_after:
                # Clamp gap_after to output_end
                after_end = min(gap.gap_after[1], output_end)
                pts, dates = await self._compute_gap(
                    node, dag, node_outputs, series_id,
                    gap.gap_after[0], after_end,
                    as_of=as_of,
                )
                computed_points += pts
                computed_dates.extend(dates)
                dispatches += 1

        # Read full range from cache (now complete)
        cached = await self._cache.read(
            series_id, output_start, output_end
        )
        series = cached if cached is not None else pd.Series(dtype=float)
        return series, gap.status, dispatches, computed_points, computed_dates

    # ------------------------------------------------------------------
    # Fully-historical convenience methods (used by both strategies)
    # ------------------------------------------------------------------

    async def _process_fully_historical_core_data_node(
        self,
        node: DAGNode,
        node_outputs: dict[str, pd.Series],
        as_of: date | None = None,
    ) -> NodeComputationLog:
        """Complete historical core data processing: fetch, cache, log."""
        start_time = time.monotonic()
        assert node.input_range is not None
        assert node.output_range is not None

        series, status, computed_points = (
            await self._process_historical_core_data_range(
                node, node.input_range[0], node.input_range[1], as_of=as_of,
            )
        )

        output = self._trim_to_range(
            series, node.output_range[0], node.output_range[1]
        )
        node_outputs[node.id] = output

        elapsed = (time.monotonic() - start_time) * 1000
        return NodeComputationLog(
            node_id=node.id,
            calc_name=node.calc_name,
            cache_status=status,
            computed=status != CacheStatus.FULL_HIT,
            computation_time_ms=elapsed,
            dispatches=0,
            cached_points_read=len(output) - computed_points,
            computed_points=computed_points,
        )

    async def _process_fully_historical_calc_node(
        self,
        node: DAGNode,
        dag: ResolvedDAG,
        node_outputs: dict[str, pd.Series],
        as_of: date | None = None,
    ) -> NodeComputationLog:
        """Complete historical calc processing: gap-detect, compute, cache, log."""
        start_time = time.monotonic()
        assert node.input_range is not None
        assert node.output_range is not None

        series_id = await self._cache.get_or_create_series(
            calc_name=node.calc_name,
            params_hash=node.params_hash,
            params=node.resolved_params,
            calc_pack=node.calc_pack,
            as_of=as_of,
            frequency=node.frequency,
        )

        output, status, dispatches, computed_points, computed_dates = (
            await self._process_historical_calc_range(
                node, dag, node_outputs, series_id,
                node.output_range[0], node.output_range[1],
                as_of=as_of,
            )
        )

        node_outputs[node.id] = output

        elapsed = (time.monotonic() - start_time) * 1000
        return NodeComputationLog(
            node_id=node.id,
            calc_name=node.calc_name,
            cache_status=status,
            computed=dispatches > 0,
            computation_time_ms=elapsed,
            dispatches=dispatches,
            cached_points_read=len(output) - computed_points,
            computed_points=computed_points,
            computed_dates=computed_dates,
        )

    # ------------------------------------------------------------------
    # Gap computation
    # ------------------------------------------------------------------

    async def _compute_gap(
        self,
        node: DAGNode,
        dag: ResolvedDAG,
        node_outputs: dict[str, pd.Series],
        series_id: int,
        gap_start: date,
        gap_end: date,
        as_of: date | None = None,
    ) -> tuple[int, list[date]]:
        """Compute one gap + lookback, cache only the gap portion.

        Also writes per-source vintage entries to ``calc_data_vintage``
        for the newly-cached range (L4b tracking).

        Returns ``(points_cached, computed_dates)``.
        """
        assert node.input_range is not None
        calendar = self._calendar_for(node)
        expanded = expand_backwards(
            gap_start, node.lookback, node.frequency, calendar,
        )
        compute_start = max(expanded, node.input_range[0])

        result = await self._dispatch_to_worker(
            node, dag, node_outputs, compute_start, gap_end
        )

        # Cache only the gap dates (not lookback data)
        cacheable = self._trim_to_range(result, gap_start, gap_end)
        if not cacheable.empty:
            await self._cache.write(series_id, cacheable)
            vintage_entries = await self._build_vintage_entries(
                node, dag, cacheable, as_of,
            )
            await self._cache.write_vintage_entries(series_id, vintage_entries)
        return len(cacheable), self._extract_dates(cacheable)

    # ------------------------------------------------------------------
    # Worker dispatch
    # ------------------------------------------------------------------

    async def _dispatch_to_worker(
        self,
        node: DAGNode,
        dag: ResolvedDAG,
        node_outputs: dict[str, pd.Series],
        compute_start: date,
        compute_end: date,
    ) -> pd.Series:
        """Gather inputs, apply alignment, dispatch to worker."""
        inputs, input_names, input_frequencies = self._gather_and_align_inputs(
            node, dag, node_outputs, compute_start, compute_end
        )

        request = ComputeRequest(
            calc_name=node.calc_name,
            inputs=inputs,
            input_names=input_names,
            params=node.resolved_params,
            input_frequencies=input_frequencies,
        )

        result = await self._workers.dispatch(node.calc_name, request)

        if not result.success:
            raise ComputationError(
                node_id=node.id,
                calc_name=node.calc_name,
                error=result.error,
            )

        return deserialize_series(result.data)

    # ------------------------------------------------------------------
    # Input gathering & alignment
    # ------------------------------------------------------------------

    def _gather_and_align_inputs(
        self,
        node: DAGNode,
        dag: ResolvedDAG,
        node_outputs: dict[str, pd.Series],
        start: date,
        end: date,
    ) -> tuple[dict[str, bytes], list[str], dict[str, str]]:
        """Gather dep outputs, apply alignment, serialize to Arrow IPC.

        Returns ``(inputs, input_names, input_frequencies)`` — the third element
        is the per-input producer frequency (from the edge's child DAGNode),
        propagated to workers so calc code can read ``series.attrs['frequency']``
        (e.g. YoY on monthly shifts 12, on quarterly shifts 4).
        """
        raw_inputs: dict[str, pd.Series] = {}
        align_modes: dict[str, str | None] = {}
        frequencies: dict[str, str] = {}

        for edge in dag.edges:
            if edge.parent_id == node.id:
                dep_output = node_outputs[edge.child_id]
                sliced = self._trim_to_range(dep_output, start, end)
                raw_inputs[edge.arg_name] = sliced
                align_modes[edge.arg_name] = edge.align
                frequencies[edge.arg_name] = dag.nodes[edge.child_id].frequency

        # Apply alignment
        aligned = apply_alignment(raw_inputs, align_modes)

        # Serialize to Arrow IPC
        input_names = sorted(aligned.keys())
        inputs = {name: serialize_series(aligned[name]) for name in input_names}
        input_frequencies = {name: frequencies[name] for name in input_names}

        return inputs, input_names, input_frequencies

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _trim_to_range(
        series: pd.Series, start: date, end: date
    ) -> pd.Series:
        """Trim a Series to ``[start, end]`` inclusive by date."""
        if series.empty:
            return series
        idx_dates = series.index.date
        mask = (idx_dates >= start) & (idx_dates <= end)
        return series[mask]

    @staticmethod
    def _extract_dates(series: pd.Series) -> list[date]:
        """Extract date objects from a Series index."""
        if series.empty:
            return []
        return [
            idx.date() if hasattr(idx, "date") else idx
            for idx in series.index
        ]
