"""DAG resolution errors."""

from __future__ import annotations


class ResolutionError(Exception):
    """Base exception for DAG resolution failures."""


class CycleDetectedError(ResolutionError):
    """A dependency cycle was found in the calculation graph."""

    def __init__(self, cycle_path: list[str]) -> None:
        self.cycle_path = cycle_path
        path_str = " -> ".join(cycle_path)
        super().__init__(f"Dependency cycle detected: {path_str}")


class MissingParameterError(ResolutionError):
    """A required parameter was not provided in the request."""

    def __init__(self, param_name: str, calc_name: str) -> None:
        self.param_name = param_name
        self.calc_name = calc_name
        super().__init__(
            f"Missing required parameter '{param_name}' for calculation '{calc_name}'"
        )


class UnknownCalculationError(ResolutionError):
    """A dependency references a calculation that is not registered."""

    def __init__(self, calc_name: str) -> None:
        self.calc_name = calc_name
        super().__init__(f"Unknown calculation: '{calc_name}'")
