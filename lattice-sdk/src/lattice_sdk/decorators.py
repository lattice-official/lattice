"""@calculation decorator for registering Lattice calculations."""

from __future__ import annotations

import inspect
from typing import Any

from lattice_sdk.descriptors import Dep, Frequency, Lookback, Param

_TYPE_MAP: dict[type, str] = {
    int: "int",
    float: "float",
    bool: "bool",
    str: "string",
}

_VALID_FREQUENCIES = frozenset({"D", "W", "M", "Q", "A"})


def _python_type_to_schema_type(annotation: Any) -> str:
    """Map a Python type annotation to a parameter schema type string."""
    return _TYPE_MAP.get(annotation, "string")


def _collect_params_from_dep(dep: Dep) -> list[Param]:
    """Extract all Param instances from a Dep's source and params."""
    found: list[Param] = []
    if isinstance(dep.source, Param):
        found.append(dep.source)
    for value in dep.params.values():
        if isinstance(value, Param):
            found.append(value)
    return found


def calculation(
    fn: Any = None,
    *,
    lookback: int | Lookback | None = None,
    lookback_param: str | None = None,
    name: str | None = None,
    description: str | None = None,
    frequency: Frequency = "D",
) -> Any:
    """Register a function as a Lattice calculation.

    This is a metadata-only decorator — it attaches a ``__lattice__`` dict to the
    function and returns it unchanged.

    Args:
        lookback: Extra historical data required. Accepts a bare ``int``
            (interpreted as business days) or a ``Lookback(n, unit)`` where
            ``unit`` is one of ``"bd"``, ``"obs"``, ``"cal"``, ``"months"``.
        lookback_param: Name of a request-time parameter that supplies the
            lookback.  Value may be an ``int`` (coerced to ``bd``) or a
            ``Lookback`` instance at request time.
        name: Override the calculation name (defaults to the function name).
        description: Override the description (defaults to the docstring).
        frequency: Output series frequency.  Defaults to ``"D"`` (daily).
    """
    if lookback is not None and lookback_param is not None:
        raise ValueError("lookback and lookback_param are mutually exclusive")
    if frequency not in _VALID_FREQUENCIES:
        raise ValueError(
            f"@calculation frequency must be one of {sorted(_VALID_FREQUENCIES)}, "
            f"got {frequency!r}"
        )

    coerced_lookback = Lookback.coerce(lookback)

    def _apply(fn: Any) -> Any:
        calc_name = name if name is not None else fn.__name__
        calc_desc = description if description is not None else (inspect.getdoc(fn) or "")

        dependencies: dict[str, Dep] = {}
        # Maps param_name -> (schema_type_str).  We use this to track which Params
        # were discovered from direct function argument defaults (with type annotations)
        # vs. from inside Dep declarations (defaulting to "string").
        param_types: dict[str, str] = {}

        sig = inspect.signature(fn)
        for arg_name, param in sig.parameters.items():
            if param.default is inspect.Parameter.empty:
                continue

            default = param.default

            if isinstance(default, Dep):
                dependencies[arg_name] = default
                for p in _collect_params_from_dep(default):
                    # Dep-internal Params default to "string"; don't overwrite
                    # a type already inferred from a direct argument annotation.
                    if p.name not in param_types:
                        param_types[p.name] = "string"

            elif isinstance(default, Param):
                # Direct Param as function argument default — use the annotation
                # for type inference.
                annotation = param.annotation
                if annotation is inspect.Parameter.empty:
                    inferred = "string"
                else:
                    inferred = _python_type_to_schema_type(annotation)
                # Direct annotation always wins (overwrite even if already seen
                # from a Dep-internal discovery).
                param_types[default.name] = inferred

        # If lookback_param is set and not already discovered, auto-add it.
        if lookback_param is not None and lookback_param not in param_types:
            param_types[lookback_param] = "int"

        parameters: dict[str, dict[str, Any]] = {
            pname: {"type": ptype, "required": True} for pname, ptype in param_types.items()
        }

        fn.__lattice__ = {
            "name": calc_name,
            "lookback": coerced_lookback,
            "lookback_param": lookback_param,
            "description": calc_desc,
            "dependencies": dependencies,
            "parameters": parameters,
            "frequency": frequency,
        }
        return fn

    # Support both @calculation and @calculation(...) syntax.
    if fn is not None:
        return _apply(fn)
    return _apply
