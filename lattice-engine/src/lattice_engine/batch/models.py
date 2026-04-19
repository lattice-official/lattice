"""Result models for batch runs."""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID


@dataclass
class BatchEntryResult:
    """Outcome of running one catalog entry through the engine."""

    entry_id: UUID
    symbol: str
    calc: str
    params: dict[str, Any]
    status: str  # "success" | "error"
    started_at: datetime.datetime
    completed_at: datetime.datetime
    data_points: int = 0
    cache_hit_pct: float = 0.0
    computation_time_ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": str(self.entry_id),
            "symbol": self.symbol,
            "calc": self.calc,
            "params": self.params,
            "status": self.status,
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat(),
            "data_points": self.data_points,
            "cache_hit_pct": round(self.cache_hit_pct, 2),
            "computation_time_ms": round(self.computation_time_ms, 2),
            "error": self.error,
        }


@dataclass
class BatchRunReport:
    """Aggregated report returned by ``run_all`` / ``run_by_*``."""

    started_at: datetime.datetime
    completed_at: datetime.datetime | None = None
    entries: list[BatchEntryResult] = field(default_factory=list)

    def add(self, result: BatchEntryResult) -> None:
        self.entries.append(result)

    @property
    def success_count(self) -> int:
        return sum(1 for e in self.entries if e.status == "success")

    @property
    def error_count(self) -> int:
        return sum(1 for e in self.entries if e.status == "error")

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "entry_count": len(self.entries),
            "success_count": self.success_count,
            "error_count": self.error_count,
            "entries": [e.to_dict() for e in self.entries],
        }
