"""Execution Engine — thin orchestrator that delegates to strategies."""

from __future__ import annotations

import time
from datetime import date
from typing import Any

import pandas as pd

from lattice_engine.cache.revision_log import RevisionLog
from lattice_engine.cache.store import CacheStore
from lattice_engine.cache.watermark import WatermarkStore
from lattice_engine.calendars import CalendarRegistry
from lattice_engine.core.errors import VintageNotSupportedError
from lattice_engine.core.registry import CoreDataRegistry
from lattice_engine.dag.resolver import DAGResolver
from lattice_engine.execution.context import LiveExecutionContext
from lattice_engine.execution.eod_strategy import EodStrategy
from lattice_engine.execution.errors import InvalidRequestError
from lattice_engine.execution.models import (
    ExecutionMetadata,
    ExecutionResult,
    NodeComputationLog,
)
from lattice_engine.execution.strategy import ExecutionStrategy
from lattice_engine.workers.manager import WorkerManager


class ExecutionEngine:
    """Orchestrates computation across the resolved DAG.

    Resolves the dependency graph, then delegates node-by-node
    processing to the selected ``ExecutionStrategy`` (EOD or live).
    """

    def __init__(
        self,
        cache: CacheStore,
        worker_manager: WorkerManager,
        core_data: CoreDataRegistry,
        dag_resolver: DAGResolver,
        live_ctx: LiveExecutionContext | None = None,
        watermark_store: WatermarkStore | None = None,
        revision_log: RevisionLog | None = None,
        calendars: CalendarRegistry | None = None,
    ) -> None:
        self._dag_resolver = dag_resolver
        self._core_data = core_data

        self._strategies: dict[str, ExecutionStrategy] = {
            "eod": EodStrategy(
                cache, worker_manager, core_data, watermark_store, revision_log,
                calendars=calendars,
            ),
        }
        if live_ctx is not None:
            from lattice_engine.execution.live_strategy import LiveStrategy

            self._strategies["live"] = LiveStrategy(
                cache, worker_manager, core_data, live_ctx,
                watermark_store, revision_log,
                calendars=calendars,
            )

    async def execute(
        self,
        calc_name: str,
        params: dict[str, Any],
        start_date: date,
        end_date: date,
        mode: str = "eod",
        as_of: date | None = None,
    ) -> ExecutionResult:
        """Full execution pipeline for a calculation request.

        ``as_of`` (optional) engages point-in-time routing — all provider
        fetches filter by ``knowledge_date <= as_of``, and the cache is
        keyed on a separate, immutable ``calc_series`` row.

        Raises:
            InvalidRequestError: If ``as_of`` is combined with live mode.
            VintageNotSupportedError: If ``as_of`` is set but any core
                source in the DAG is backed by a non-vintage provider.
        """
        if as_of is not None and mode == "live":
            raise InvalidRequestError(
                "Cannot combine as_of with live mode. as_of is for "
                "historical point-in-time queries; live mode serves "
                "today's pre-EOD data."
            )

        strategy = self._strategies.get(mode)
        if strategy is None:
            raise ValueError(f"Unsupported mode: '{mode}'")

        overall_start = time.monotonic()

        # 1. Resolve the DAG
        dag = self._dag_resolver.resolve(calc_name, params, start_date, end_date)

        # 2. If as_of, upfront-check every core source supports vintage.
        if as_of is not None:
            for node_id in dag.execution_order:
                node = dag.nodes[node_id]
                if node.is_core_data and not self._core_data.supports_vintage(
                    node.calc_name
                ):
                    raise VintageNotSupportedError(
                        f"Request as_of={as_of} but core source "
                        f"'{node.calc_name}' is backed by a non-vintage "
                        f"provider. Point-in-time queries require all "
                        f"leaf sources to support vintages."
                    )

        # 3. Process nodes in execution order (leaves first)
        node_outputs: dict[str, pd.Series] = {}
        computation_log: list[NodeComputationLog] = []

        for node_id in dag.execution_order:
            node = dag.nodes[node_id]
            effective_as_of = self._resolve_effective_as_of(node, dag, as_of)
            if node.is_core_data:
                log_entry = await strategy.process_core_data_node(
                    node, node_outputs, as_of=effective_as_of,
                )
            else:
                log_entry = await strategy.process_calc_node(
                    node, dag, node_outputs, as_of=effective_as_of,
                )
            computation_log.append(log_entry)

        # 4. Extract root output, trimmed to requested range
        root_output = node_outputs[dag.root_node_id]
        result_data = ExecutionStrategy._trim_to_range(
            root_output, start_date, end_date
        )

        # 5. Build metadata
        metadata = self._build_metadata(
            dag, computation_log, result_data, mode, as_of,
        )

        return ExecutionResult(data=result_data, metadata=metadata)

    # ------------------------------------------------------------------
    # Effective as_of per node
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_effective_as_of(
        node, dag, request_as_of: date | None,
    ) -> date | None:
        """Resolve the ``as_of`` that applies to this specific node.

        Priority:
        1. ``Dep(as_of=...)`` override on the incoming edge — not yet
           wired (Chunk 9). For now this method is a pass-through
           returning ``request_as_of``.
        2. Request-level ``as_of``.
        3. ``None`` (latest-tracking).
        """
        return request_as_of

    # ------------------------------------------------------------------
    # Metadata aggregation
    # ------------------------------------------------------------------

    @staticmethod
    def _build_metadata(
        dag,
        computation_log: list[NodeComputationLog],
        result_data: pd.Series,
        mode: str,
        as_of: date | None = None,
    ) -> ExecutionMetadata:
        overall_elapsed = 0.0
        for log in computation_log:
            overall_elapsed += log.computation_time_ms

        cache_hit_nodes = sum(1 for log in computation_log if not log.computed)
        computed_nodes = sum(1 for log in computation_log if log.computed)

        # Derive root-level computed/cached date lists
        root_log = next(
            log for log in computation_log
            if log.node_id == dag.root_node_id
        )
        all_result_dates = [
            idx.date() if hasattr(idx, "date") else idx
            for idx in result_data.index
        ]
        root_computed_set = set(root_log.computed_dates)
        root_computed_dates = [d for d in all_result_dates if d in root_computed_set]
        root_cached_dates = [d for d in all_result_dates if d not in root_computed_set]

        # Aggregate live metadata from node logs
        live_sources: list[str] = []
        stale_warnings: list[str] = []
        eod_fallback_sources: list[str] = []
        for log in computation_log:
            if log.live_source_used:
                live_sources.append(log.calc_name)
            if log.stale_warning is not None:
                stale_warnings.append(log.stale_warning)
            if log.eod_fallback:
                eod_fallback_sources.append(log.calc_name)

        return ExecutionMetadata(
            total_time_ms=overall_elapsed,
            dag_nodes=len(dag.nodes),
            cache_hit_nodes=cache_hit_nodes,
            computed_nodes=computed_nodes,
            total_dispatches=sum(log.dispatches for log in computation_log),
            node_details=computation_log,
            calc_pack=dag.nodes[dag.root_node_id].calc_pack,
            computed_dates=root_computed_dates,
            cached_dates=root_cached_dates,
            mode=mode,
            live_sources=live_sources,
            stale_warnings=stale_warnings,
            eod_fallback_sources=eod_fallback_sources,
            effective_as_of=as_of,
            immutable=as_of is not None,
        )
