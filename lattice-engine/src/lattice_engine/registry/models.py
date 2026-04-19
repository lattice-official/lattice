"""Data models for the Function Registry.

These are the engine-side representations of calculation metadata, constructed
from ``calc_manifest.yaml`` files.  They deliberately do **not** import SDK
descriptor classes (``Dep``, ``Param``) — the engine never imports calc pack
code.  ``ParamRef`` is the engine's equivalent of the SDK's ``Param``
descriptor, representing a ``{param: name}`` YAML reference.

Value types — ``Frequency``, ``Lookback`` — are imported from ``lattice_sdk``
because they are shared protocol types (no behaviour, no heavy deps) and
duplicating them would invite drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from lattice_sdk.descriptors import Frequency, Lookback


@dataclass(frozen=True)
class CalcPackInfo:
    """Metadata about a calc pack (from the ``calc_pack:`` YAML section)."""

    name: str  # e.g. "lattice-transforms"
    package: str  # Python importable name, e.g. "lattice_transforms"
    version: str  # e.g. "1.0.0"
    requires_python: str | None  # e.g. ">=3.13", None if not specified

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "package": self.package,
            "version": self.version,
            "requires_python": self.requires_python,
        }


@dataclass(frozen=True)
class ParameterSpec:
    """Schema for a single calculation parameter."""

    type: str  # "string" | "int" | "float" | "bool"
    required: bool

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "required": self.required}


@dataclass(frozen=True)
class ParamRef:
    """A ``{param: name}`` reference resolved at request time by the DAG resolver."""

    param_name: str

    def to_dict(self) -> dict[str, Any]:
        return {"param": self.param_name}


@dataclass(frozen=True)
class DependencySpec:
    """Metadata for a single upstream dependency."""

    source: str | ParamRef
    params: dict[str, Any]  # values can be literals or ParamRef instances
    frequency: Frequency | None = None  # None = inherit from source
    align: str | ParamRef | None = None  # align mode, ParamRef, or None
    as_of: str | date | None = None  # "latest", date instance, or None (inherit)

    def to_dict(self) -> dict[str, Any]:
        def _serialize(v: Any) -> Any:
            if isinstance(v, ParamRef):
                return v.to_dict()
            return v

        result: dict[str, Any] = {
            "source": self.source.to_dict() if isinstance(self.source, ParamRef) else self.source,
            "params": {k: _serialize(v) for k, v in self.params.items()},
        }
        if self.frequency is not None:
            result["frequency"] = self.frequency
        if self.align is not None:
            result["align"] = _serialize(self.align)
        if self.as_of is not None:
            result["as_of"] = (
                self.as_of if isinstance(self.as_of, str) else str(self.as_of)
            )
        return result


@dataclass(frozen=True)
class CalculationEntry:
    """Complete metadata for a registered calculation."""

    name: str
    description: str
    lookback: Lookback | None
    lookback_param: str | None
    dependencies: dict[str, DependencySpec]
    parameters: dict[str, ParameterSpec]
    calc_pack: str  # owning calc pack name
    frequency: Frequency = "D"

    def __post_init__(self) -> None:
        # Accept bare ints in test fixtures; manifest parser always hands
        # in a Lookback, so this is purely for construction ergonomics.
        if isinstance(self.lookback, int) and not isinstance(self.lookback, bool):
            object.__setattr__(self, "lookback", Lookback(self.lookback, "bd"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "lookback": self.lookback.to_dict() if self.lookback is not None else None,
            "lookback_param": self.lookback_param,
            "dependencies": {k: v.to_dict() for k, v in self.dependencies.items()},
            "parameters": {k: v.to_dict() for k, v in self.parameters.items()},
            "calc_pack": self.calc_pack,
            "frequency": self.frequency,
        }
