"""Worker subsystem data models.

Defines lifecycle state, error hierarchy, request/result types for dispatching
computation to subprocess workers, and status snapshots for the API layer.
"""

from __future__ import annotations

import enum
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

# ---------------------------------------------------------------------------
# Worker state machine
# ---------------------------------------------------------------------------


class WorkerState(enum.Enum):
    """Lifecycle states for a single worker process.

    ::

        STARTING -> READY <-> BUSY -> READY  (normal cycle)
                         -> UNHEALTHY -> DEAD (respawn)
        STARTING -> FAILED                    (startup failure)
        ANY      -> SHUTTING_DOWN -> DEAD     (graceful shutdown)
    """

    STARTING = "starting"
    READY = "ready"
    BUSY = "busy"
    UNHEALTHY = "unhealthy"
    SHUTTING_DOWN = "shutting_down"
    DEAD = "dead"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class WorkerError(Exception):
    """Base exception for worker subsystem errors."""


class WorkerStartupError(WorkerError):
    """Worker failed to start or send a valid ready signal."""


class WorkerCrashError(WorkerError):
    """Worker process exited unexpectedly during an operation."""


class WorkerRegistrationError(WorkerError):
    """Worker's calculation list does not match the manifest."""


class WorkerPoolExhaustedError(WorkerError):
    """No workers available and pool cannot recover."""


class WorkerTimeoutError(WorkerError):
    """Operation timed out (heartbeat or startup)."""


# ---------------------------------------------------------------------------
# Compute request / result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComputeRequest:
    """A computation request to be dispatched to a worker."""

    calc_name: str
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    inputs: dict[str, bytes] = field(default_factory=dict)
    input_names: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    input_frequencies: dict[str, str] = field(default_factory=dict)

    def to_control_msg(self) -> dict[str, Any]:
        """Serialize to the JSON control frame expected by the harness."""
        return {
            "type": "compute",
            "calc": self.calc_name,
            "request_id": self.request_id,
            "inputs": self.input_names,
            "params": self.params,
            "input_frequencies": self.input_frequencies,
        }


@dataclass(frozen=True)
class ComputeError:
    """Structured error returned by a worker."""

    error_type: str
    message: str
    traceback: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "error_type": self.error_type,
            "message": self.message,
        }
        if self.traceback:
            d["traceback"] = self.traceback
        return d


@dataclass(frozen=True)
class ComputeResult:
    """Result of a computation dispatched to a worker."""

    success: bool
    data: bytes | None = None
    error: ComputeError | None = None
    request_id: str | None = None

    @classmethod
    def from_success(cls, data: bytes, request_id: str) -> ComputeResult:
        return cls(success=True, data=data, request_id=request_id)

    @classmethod
    def from_error(
        cls, error_msg: dict[str, Any], request_id: str | None = None
    ) -> ComputeResult:
        return cls(
            success=False,
            error=ComputeError(
                error_type=error_msg.get("error_type", "UnknownError"),
                message=error_msg.get("message", ""),
                traceback=error_msg.get("traceback"),
            ),
            request_id=request_id,
        )

    @classmethod
    def from_crash(
        cls, reason: str, request_id: str | None = None
    ) -> ComputeResult:
        return cls(
            success=False,
            error=ComputeError(
                error_type="WorkerCrashError",
                message=reason,
            ),
            request_id=request_id,
        )


# ---------------------------------------------------------------------------
# Status snapshots (for API serialization)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkerStatus:
    """Status snapshot for a single worker."""

    worker_id: str
    pid: int | None
    state: str
    calculations: list[str]
    last_heartbeat: str | None
    started_at: str | None
    uptime_seconds: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "pid": self.pid,
            "state": self.state,
            "calculations": self.calculations,
            "last_heartbeat": self.last_heartbeat,
            "started_at": self.started_at,
            "uptime_seconds": self.uptime_seconds,
        }


@dataclass(frozen=True)
class PoolStatus:
    """Status snapshot for a calc pack's worker pool."""

    calc_pack: str
    workers: list[WorkerStatus]
    max_workers: int
    restart_policy: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "calc_pack": self.calc_pack,
            "workers": [w.to_dict() for w in self.workers],
            "max_workers": self.max_workers,
            "restart_policy": self.restart_policy,
        }


@dataclass(frozen=True)
class ManagerStatus:
    """Status snapshot for the entire worker manager."""

    pools: list[PoolStatus]

    def to_dict(self) -> dict[str, Any]:
        return {"pools": [p.to_dict() for p in self.pools]}


def _now_utc() -> datetime:
    """Return the current UTC datetime (extracted for testability)."""
    return datetime.now(UTC)
