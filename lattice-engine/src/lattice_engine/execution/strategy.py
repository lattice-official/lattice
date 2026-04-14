"""ExecutionStrategy — abstract base for EOD and live execution modes.

Shared utilities (worker dispatch, gap computation, input gathering,
trimming) live here so both ``EodStrategy`` and ``LiveStrategy`` can
reuse them without duplication.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from datetime import date, timedelta
from typing import Any

import pandas as pd

from lattice_engine.cache.store import CacheStatus, CacheStore
from lattice_engine.core.registry import CoreDataRegistry
from lattice_engine.dag.lookback import estimate_calendar_days_for_lookback
from lattice_engine.dag.models import DAGNode, ResolvedDAG
from lattice_engine.execution.alignment import apply_alignment
from lattice_engine.execution.errors import (
    ComputationError,
    CoreDataFetchError,
)
from lattice_engine.execution.models import NodeComputationLog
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
    ) -> None:
        self._cache = cache
        self._workers = workers
        self._core_data = core_data

    # ------------------------------------------------------------------
    # Abstract interface — one method per node kind
    # ------------------------------------------------------------------

    @abstractmethod
    async def process_core_data_node(
        self,
        node: DAGNode,
        node_outputs: dict[str, pd.Series],
    ) -> NodeComputationLog:
        """Process a core data leaf node."""

    @abstractmethod
    async def process_calc_node(
        self,
        node: DAGNode,
        dag: ResolvedDAG,
        node_outputs: dict[str, pd.Series],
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
    ) -> tuple[pd.Series, CacheStatus, int]:
        """Fetch core data for ``[fetch_start, fetch_end]``, caching gaps.

        Returns ``(series, cache_status, computed_points)``.
        Does **not** write to ``node_outputs``.
        """
        series_id = await self._cache.get_or_create_series(
            calc_name=node.calc_name,
            params_hash=node.params_hash,
            params={},
            calc_pack="__core__",
        )

        gap = await self._cache.detect_gaps(series_id, fetch_start, fetch_end)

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
                    data = await self._core_data.fetch(
                        node.calc_name, r_start, r_end
                    )
                except Exception as exc:
                    raise CoreDataFetchError(node.calc_name, exc) from exc
                if not data.empty:
                    await self._cache.write(series_id, data)
                    computed_points += len(data)

        # Read full range from cache
        cached = await self._cache.read(series_id, fetch_start, fetch_end)
        series = cached if cached is not None else pd.Series(dtype=float)
        return series, gap.status, computed_points

    async def _process_historical_calc_range(
        self,
        node: DAGNode,
        dag: ResolvedDAG,
        node_outputs: dict[str, pd.Series],
        series_id: int,
        output_start: date,
        output_end: date,
        lookback_days: int,
    ) -> tuple[pd.Series, CacheStatus, int, int, list[date]]:
        """Gap-detect, compute, and cache for ``[output_start, output_end]``.

        For ``FULL_MISS`` the compute range is derived from *output_start*
        and *output_end* (not from ``node.input_range``), so callers can
        restrict to a historical sub-range without wasting work.

        Returns ``(series, cache_status, dispatches, computed_points,
        computed_dates)``.  Does **not** write to ``node_outputs``.
        """
        gap = await self._cache.detect_gaps(
            series_id, output_start, output_end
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
            lookback_cal_days = estimate_calendar_days_for_lookback(
                node.lookback
            )
            assert node.input_range is not None
            compute_start = max(
                output_start - timedelta(days=lookback_cal_days),
                node.input_range[0],
            )

            result = await self._dispatch_to_worker(
                node, dag, node_outputs, compute_start, output_end
            )
            cacheable = self._trim_to_range(
                result, output_start, output_end
            )
            if not cacheable.empty:
                await self._cache.write(series_id, cacheable)
                computed_dates = self._extract_dates(cacheable)
            computed_points = len(cacheable)
            dispatches = 1

        else:
            # PARTIAL — one or two gaps
            if gap.gap_before:
                pts, dates = await self._compute_gap(
                    node, dag, node_outputs, series_id,
                    gap.gap_before[0], gap.gap_before[1], lookback_days,
                )
                computed_points += pts
                computed_dates.extend(dates)
                dispatches += 1

            if gap.gap_after:
                # Clamp gap_after to output_end
                after_end = min(gap.gap_after[1], output_end)
                pts, dates = await self._compute_gap(
                    node, dag, node_outputs, series_id,
                    gap.gap_after[0], after_end, lookback_days,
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
    ) -> NodeComputationLog:
        """Complete historical core data processing: fetch, cache, log."""
        start_time = time.monotonic()
        assert node.input_range is not None
        assert node.output_range is not None

        series, status, computed_points = (
            await self._process_historical_core_data_range(
                node, node.input_range[0], node.input_range[1]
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
        )

        lookback_days = estimate_calendar_days_for_lookback(node.lookback)

        output, status, dispatches, computed_points, computed_dates = (
            await self._process_historical_calc_range(
                node, dag, node_outputs, series_id,
                node.output_range[0], node.output_range[1], lookback_days,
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
        lookback_days: int,
    ) -> tuple[int, list[date]]:
        """Compute one gap + lookback, cache only the gap portion.

        Returns ``(points_cached, computed_dates)``.
        """
        assert node.input_range is not None
        compute_start = max(
            gap_start - timedelta(days=lookback_days),
            node.input_range[0],
        )

        result = await self._dispatch_to_worker(
            node, dag, node_outputs, compute_start, gap_end
        )

        # Cache only the gap dates (not lookback data)
        cacheable = self._trim_to_range(result, gap_start, gap_end)
        if not cacheable.empty:
            await self._cache.write(series_id, cacheable)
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
        inputs, input_names = self._gather_and_align_inputs(
            node, dag, node_outputs, compute_start, compute_end
        )

        request = ComputeRequest(
            calc_name=node.calc_name,
            inputs=inputs,
            input_names=input_names,
            params=node.resolved_params,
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
    ) -> tuple[dict[str, bytes], list[str]]:
        """Gather dep outputs, apply alignment, serialize to Arrow IPC."""
        raw_inputs: dict[str, pd.Series] = {}
        align_modes: dict[str, str | None] = {}

        for edge in dag.edges:
            if edge.parent_id == node.id:
                dep_output = node_outputs[edge.child_id]
                sliced = self._trim_to_range(dep_output, start, end)
                raw_inputs[edge.arg_name] = sliced
                align_modes[edge.arg_name] = edge.align

        # Apply alignment
        aligned = apply_alignment(raw_inputs, align_modes)

        # Serialize to Arrow IPC
        input_names = sorted(aligned.keys())
        inputs = {name: serialize_series(aligned[name]) for name in input_names}

        return inputs, input_names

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
