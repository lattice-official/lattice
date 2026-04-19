"""Execution engine errors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lattice_engine.workers.models import ComputeError


class ExecutionError(Exception):
    """Base exception for execution engine failures."""


class ComputationError(ExecutionError):
    """A worker computation failed."""

    def __init__(
        self,
        node_id: str,
        calc_name: str,
        error: ComputeError | None,
    ) -> None:
        self.node_id = node_id
        self.calc_name = calc_name
        self.compute_error = error
        message = f"Computation failed for '{calc_name}' (node {node_id})"
        if error:
            message += f": [{error.error_type}] {error.message}"
        super().__init__(message)


class CoreDataFetchError(ExecutionError):
    """Failed to fetch core data for a leaf node."""

    def __init__(self, source: str, original: Exception) -> None:
        self.source = source
        self.original = original
        super().__init__(f"Failed to fetch core data '{source}': {original}")


class InputGatherError(ExecutionError):
    """Failed to gather or align inputs for a node."""

    def __init__(self, node_id: str, message: str) -> None:
        self.node_id = node_id
        super().__init__(f"Input gathering failed for node {node_id}: {message}")


class StaleDataError(ExecutionError):
    """Live data for a source is stale and the staleness policy is ``error``."""

    def __init__(self, source: str, message: str) -> None:
        self.source = source
        super().__init__(message)


class InvalidRequestError(ExecutionError):
    """Request combines incompatible options (e.g. ``as_of`` + live mode)."""
