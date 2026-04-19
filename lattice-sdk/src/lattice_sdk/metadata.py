"""Structured metadata extraction from @calculation-decorated functions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from lattice_sdk.descriptors import Dep, Frequency, Lookback, Param


@dataclass(frozen=True)
class ParamSchema:
    """Schema for a single calculation parameter."""

    type: str  # "string", "int", "float", "bool"
    required: bool  # Always True in Phase 1

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "required": self.required}


@dataclass(frozen=True)
class DepMetadata:
    """Metadata for a single upstream dependency."""

    source: str | Param
    params: dict[str, Any]  # values can be literals or Param instances
    frequency: Frequency | None = None  # None = inherit from source
    align: str | Param | None = None  # alignment mode or Param() or None
    as_of: str | date | None = None  # "latest", date, or None (inherit)

    def to_dict(self) -> dict[str, Any]:
        def _serialize_value(v: Any) -> Any:
            if isinstance(v, Param):
                return {"param": v.name}
            return v

        source = {"param": self.source.name} if isinstance(self.source, Param) else self.source

        result: dict[str, Any] = {
            "source": source,
            "params": {k: _serialize_value(v) for k, v in self.params.items()},
        }
        if self.frequency is not None:
            result["frequency"] = self.frequency
        if self.align is not None:
            result["align"] = _serialize_value(self.align)
        if self.as_of is not None:
            result["as_of"] = (
                self.as_of if isinstance(self.as_of, str) else str(self.as_of)
            )
        return result


@dataclass(frozen=True)
class CalcMetadata:
    """Complete metadata for a Lattice calculation."""

    name: str
    lookback: Lookback | None
    lookback_param: str | None
    description: str
    dependencies: dict[str, DepMetadata]  # arg_name -> dep info
    parameters: dict[str, ParamSchema]  # param_name -> schema
    frequency: Frequency = "D"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "lookback": self.lookback.to_dict() if self.lookback is not None else None,
            "lookback_param": self.lookback_param,
            "description": self.description,
            "dependencies": {k: v.to_dict() for k, v in self.dependencies.items()},
            "parameters": {k: v.to_dict() for k, v in self.parameters.items()},
            "frequency": self.frequency,
        }


def extract_metadata(fn: Any) -> CalcMetadata:
    """Extract structured metadata from a ``@calculation``-decorated function.

    Raises:
        ValueError: If *fn* does not have a ``__lattice__`` attribute
            (i.e. it was not decorated with ``@calculation``).
    """
    lattice: dict[str, Any] | None = getattr(fn, "__lattice__", None)
    if lattice is None:
        raise ValueError(f"{fn!r} is not decorated with @calculation")

    dependencies: dict[str, DepMetadata] = {}
    for arg_name, dep in lattice["dependencies"].items():
        if not isinstance(dep, Dep):  # pragma: no cover — defensive
            continue
        dependencies[arg_name] = DepMetadata(
            source=dep.source,
            params=dict(dep.params),
            frequency=dep.frequency,
            align=dep.align,
            as_of=dep.as_of,
        )

    parameters: dict[str, ParamSchema] = {}
    for param_name, schema in lattice["parameters"].items():
        parameters[param_name] = ParamSchema(
            type=schema["type"],
            required=schema["required"],
        )

    return CalcMetadata(
        name=lattice["name"],
        lookback=lattice["lookback"],
        lookback_param=lattice["lookback_param"],
        description=lattice["description"],
        dependencies=dependencies,
        parameters=parameters,
        frequency=lattice.get("frequency", "D"),
    )
