"""Data models for execution results and metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from lattice_engine.cache.store import CacheStatus


@dataclass
class NodeComputationLog:
    """Per-node computation record."""

    node_id: str
    calc_name: str
    cache_status: CacheStatus
    computed: bool  # whether any worker dispatch occurred
    computation_time_ms: float
    dispatches: int  # 0 for cache hit, 1-2 for gap fills
    cached_points_read: int
    computed_points: int
    computed_dates: list[date] = field(default_factory=list)

    # Live mode fields (defaults are safe for EOD)
    live_source_used: bool = False
    stale_warning: str | None = None
    eod_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "node_id": self.node_id,
            "calc_name": self.calc_name,
            "cache_status": self.cache_status.value,
            "computed": self.computed,
            "computation_time_ms": round(self.computation_time_ms, 2),
            "dispatches": self.dispatches,
            "cached_points_read": self.cached_points_read,
            "computed_points": self.computed_points,
        }
        # Include live fields only when set
        if self.live_source_used:
            d["live_source_used"] = True
        if self.stale_warning is not None:
            d["stale_warning"] = self.stale_warning
        if self.eod_fallback:
            d["eod_fallback"] = True
        return d


@dataclass
class ExecutionMetadata:
    """Aggregated metadata for a full execution request."""

    total_time_ms: float
    dag_nodes: int
    cache_hit_nodes: int
    computed_nodes: int
    total_dispatches: int
    node_details: list[NodeComputationLog]
    calc_pack: str
    computed_dates: list[date] = field(default_factory=list)
    cached_dates: list[date] = field(default_factory=list)

    # Live mode fields
    mode: str = "eod"
    live_sources: list[str] = field(default_factory=list)
    stale_warnings: list[str] = field(default_factory=list)
    eod_fallback_sources: list[str] = field(default_factory=list)

    # Vintage / PIT fields (Step 16)
    effective_as_of: date | None = None
    immutable: bool = False

    @property
    def cache_hit_pct(self) -> float:
        if self.dag_nodes == 0:
            return 0.0
        return self.cache_hit_nodes / self.dag_nodes * 100.0

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "total_time_ms": round(self.total_time_ms, 2),
            "dag_nodes": self.dag_nodes,
            "cache_hit_pct": round(self.cache_hit_pct, 2),
            "cache_hit_nodes": self.cache_hit_nodes,
            "computed_nodes": self.computed_nodes,
            "total_dispatches": self.total_dispatches,
            "calc_pack": self.calc_pack,
            "computed_dates": [str(d) for d in self.computed_dates],
            "cached_dates": [str(d) for d in self.cached_dates],
            "node_details": [n.to_dict() for n in self.node_details],
            "mode": self.mode,
        }
        # Include live fields only when in live mode
        if self.mode == "live":
            d["live_sources"] = self.live_sources
            d["stale_warnings"] = self.stale_warnings
            d["eod_fallback_sources"] = self.eod_fallback_sources
        # Vintage / PIT — surface only when engaged.
        if self.effective_as_of is not None:
            d["effective_as_of"] = str(self.effective_as_of)
            d["immutable"] = self.immutable
        return d


@dataclass
class ExecutionResult:
    """Final result of an execution request."""

    data: pd.Series
    metadata: ExecutionMetadata

    def to_dict(self) -> dict[str, Any]:
        return {
            "data": {
                str(idx.date() if hasattr(idx, "date") else idx): float(val)
                for idx, val in self.data.items()
            },
            "metadata": self.metadata.to_dict(),
        }
