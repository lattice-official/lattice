"""YAML manifest parser for calc packs.

Parses ``calc_manifest.yaml`` files into structured :mod:`~lattice_engine.registry.models`
objects.  All single-manifest validations are performed here; cross-pack
validations (duplicate names, dependency target resolution) are handled by
:class:`~lattice_engine.registry.registry.FunctionRegistry`.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from lattice_sdk.descriptors import Lookback

from lattice_engine.registry.models import (
    CalcPackInfo,
    CalculationEntry,
    DependencySpec,
    ParamRef,
    ParameterSpec,
)

_CALC_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_VALID_PARAM_TYPES = frozenset({"string", "int", "float", "bool"})
_VALID_ALIGN_MODES = frozenset({"inner", "asof", "upsample:ffill", "downsample:last"})
_VALID_FREQUENCIES = frozenset({"D", "W", "M", "Q", "A"})
_VALID_LOOKBACK_UNITS = frozenset({"bd", "obs", "cal", "months"})


class ManifestError(Exception):
    """Raised when a ``calc_manifest.yaml`` is structurally invalid."""

    def __init__(self, path: Path | str, message: str) -> None:
        self.path = Path(path)
        self.manifest_message = message
        super().__init__(f"{path}: {message}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_manifest(path: Path) -> tuple[CalcPackInfo, list[CalculationEntry]]:
    """Parse a ``calc_manifest.yaml`` into structured data.

    Returns a ``(CalcPackInfo, list[CalculationEntry])`` tuple.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ManifestError: If the manifest is structurally invalid.
    """
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ManifestError(path, f"invalid YAML: {exc}") from exc

    if not isinstance(raw, dict):
        raise ManifestError(path, "manifest must be a YAML mapping")

    pack_info = _parse_calc_pack_section(path, raw)
    entries = _parse_calculations(path, raw, pack_info.name)
    return pack_info, entries


# ---------------------------------------------------------------------------
# calc_pack section
# ---------------------------------------------------------------------------


def _parse_calc_pack_section(path: Path, raw: dict[str, Any]) -> CalcPackInfo:
    calc_pack = raw.get("calc_pack")
    if calc_pack is None:
        raise ManifestError(path, "missing required section 'calc_pack'")

    if isinstance(calc_pack, str):
        raise ManifestError(
            path,
            "calc_pack must be a mapping with 'name', 'package', and 'version' fields, "
            f"got string: '{calc_pack}'",
        )

    if not isinstance(calc_pack, dict):
        raise ManifestError(path, "calc_pack must be a mapping")

    name = _require_str(path, calc_pack, "name", section="calc_pack")
    package = _require_str(path, calc_pack, "package", section="calc_pack")
    version = _require_str(path, calc_pack, "version", section="calc_pack")
    requires_python = calc_pack.get("requires_python")

    if requires_python is not None and not isinstance(requires_python, str):
        raise ManifestError(
            path, f"calc_pack.requires_python must be a string, got {type(requires_python).__name__}"
        )

    return CalcPackInfo(
        name=name,
        package=package,
        version=version,
        requires_python=requires_python,
    )


# ---------------------------------------------------------------------------
# calculations section
# ---------------------------------------------------------------------------


def _parse_calculations(
    path: Path, raw: dict[str, Any], calc_pack_name: str
) -> list[CalculationEntry]:
    calculations = raw.get("calculations")
    if calculations is None:
        raise ManifestError(path, "missing required section 'calculations'")

    if not isinstance(calculations, list):
        raise ManifestError(path, "'calculations' must be a list")

    seen_names: set[str] = set()
    entries: list[CalculationEntry] = []

    for idx, calc_raw in enumerate(calculations):
        if not isinstance(calc_raw, dict):
            raise ManifestError(path, f"calculations[{idx}] must be a mapping")
        entry = _parse_single_calculation(path, calc_raw, idx, calc_pack_name)
        if entry.name in seen_names:
            raise ManifestError(path, f"duplicate calculation name '{entry.name}' within manifest")
        seen_names.add(entry.name)
        entries.append(entry)

    return entries


def _parse_single_calculation(
    path: Path, raw: dict[str, Any], idx: int, calc_pack_name: str
) -> CalculationEntry:
    prefix = f"calculations[{idx}]"

    # --- name ---
    name = _require_str(path, raw, "name", section=prefix)
    if not _CALC_NAME_RE.match(name):
        raise ManifestError(
            path,
            f"{prefix}: invalid calculation name '{name}' "
            f"— must match [a-z][a-z0-9_]*",
        )

    # --- description ---
    description = raw.get("description", "")
    if not isinstance(description, str):
        raise ManifestError(
            path, f"{prefix}: 'description' must be a string"
        )

    # --- lookback / lookback_param ---
    raw_lookback = raw.get("lookback")
    lookback_param = raw.get("lookback_param")

    if raw_lookback is not None and lookback_param is not None:
        raise ManifestError(
            path,
            f"{prefix} ('{name}'): 'lookback' and 'lookback_param' are mutually exclusive",
        )

    lookback = _parse_lookback(path, raw_lookback, prefix, name)

    if lookback_param is not None and not isinstance(lookback_param, str):
        raise ManifestError(
            path,
            f"{prefix} ('{name}'): 'lookback_param' must be a string",
        )

    # --- frequency ---
    freq_raw = raw.get("frequency", "D")
    if not isinstance(freq_raw, str) or freq_raw not in _VALID_FREQUENCIES:
        raise ManifestError(
            path,
            f"{prefix} ('{name}'): 'frequency' must be one of "
            f"{sorted(_VALID_FREQUENCIES)}, got {freq_raw!r}",
        )

    # --- parameters ---
    parameters = _parse_parameters(path, raw.get("parameters"), prefix, name)

    # --- lookback_param must reference a declared parameter ---
    if lookback_param is not None and lookback_param not in parameters:
        raise ManifestError(
            path,
            f"{prefix} ('{name}'): lookback_param '{lookback_param}' "
            f"is not declared in parameters",
        )

    # --- dependencies ---
    dependencies = _parse_dependencies(path, raw.get("dependencies"), prefix, name, parameters)

    return CalculationEntry(
        name=name,
        description=description,
        lookback=lookback,
        lookback_param=lookback_param,
        dependencies=dependencies,
        parameters=parameters,
        calc_pack=calc_pack_name,
        frequency=freq_raw,
    )


def _parse_lookback(
    path: Path, raw: Any, prefix: str, name: str
) -> Lookback | None:
    """Parse a manifest lookback field.

    Accepts ``None``, a non-negative ``int`` (interpreted as business days),
    or a mapping ``{n: <int>, unit: <bd|obs|cal|months>}``.
    """
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ManifestError(
            path,
            f"{prefix} ('{name}'): 'lookback' must be a non-negative integer or "
            f"{{n, unit}} mapping, got boolean {raw!r}",
        )
    if isinstance(raw, int):
        if raw < 0:
            raise ManifestError(
                path,
                f"{prefix} ('{name}'): 'lookback' must be non-negative, got {raw!r}",
            )
        return Lookback(raw, "bd")
    if isinstance(raw, dict):
        if "n" not in raw:
            raise ManifestError(
                path,
                f"{prefix} ('{name}'): 'lookback' mapping must contain 'n'",
            )
        n = raw["n"]
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise ManifestError(
                path,
                f"{prefix} ('{name}'): 'lookback.n' must be a non-negative integer, got {n!r}",
            )
        unit = raw.get("unit", "bd")
        if unit not in _VALID_LOOKBACK_UNITS:
            raise ManifestError(
                path,
                f"{prefix} ('{name}'): 'lookback.unit' must be one of "
                f"{sorted(_VALID_LOOKBACK_UNITS)}, got {unit!r}",
            )
        return Lookback(n, unit)
    raise ManifestError(
        path,
        f"{prefix} ('{name}'): 'lookback' must be a non-negative integer or "
        f"{{n, unit}} mapping, got {type(raw).__name__}",
    )


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------


def _parse_parameters(
    path: Path,
    raw: Any,
    prefix: str,
    calc_name: str,
) -> dict[str, ParameterSpec]:
    if raw is None:
        return {}

    if not isinstance(raw, dict):
        raise ManifestError(path, f"{prefix} ('{calc_name}'): 'parameters' must be a mapping")

    params: dict[str, ParameterSpec] = {}
    for param_name, param_raw in raw.items():
        if not isinstance(param_raw, dict):
            raise ManifestError(
                path,
                f"{prefix} ('{calc_name}'): parameter '{param_name}' must be a mapping",
            )

        ptype = _require_str(
            path, param_raw, "type",
            section=f"{prefix} ('{calc_name}') parameter '{param_name}'",
        )
        if ptype not in _VALID_PARAM_TYPES:
            raise ManifestError(
                path,
                f"{prefix} ('{calc_name}'): parameter '{param_name}' has invalid type "
                f"'{ptype}' — must be one of {sorted(_VALID_PARAM_TYPES)}",
            )

        required = param_raw.get("required", True)
        if not isinstance(required, bool):
            raise ManifestError(
                path,
                f"{prefix} ('{calc_name}'): parameter '{param_name}' "
                f"'required' must be a boolean",
            )

        params[param_name] = ParameterSpec(type=ptype, required=required)

    return params


# ---------------------------------------------------------------------------
# dependencies
# ---------------------------------------------------------------------------


def _parse_dependencies(
    path: Path,
    raw: Any,
    prefix: str,
    calc_name: str,
    parameters: dict[str, ParameterSpec],
) -> dict[str, DependencySpec]:
    if raw is None:
        return {}

    if not isinstance(raw, dict):
        raise ManifestError(path, f"{prefix} ('{calc_name}'): 'dependencies' must be a mapping")

    deps: dict[str, DependencySpec] = {}
    for arg_name, dep_raw in raw.items():
        if not isinstance(dep_raw, dict):
            raise ManifestError(
                path,
                f"{prefix} ('{calc_name}'): dependency '{arg_name}' must be a mapping",
            )

        # --- source ---
        if "source" not in dep_raw:
            raise ManifestError(
                path,
                f"{prefix} ('{calc_name}'): dependency '{arg_name}' "
                f"is missing required field 'source'",
            )

        source = _parse_source_or_value(
            path, dep_raw["source"], prefix, calc_name, arg_name, "source", parameters
        )

        # --- params (defaults to empty dict) ---
        dep_params_raw = dep_raw.get("params", {})
        if not isinstance(dep_params_raw, dict):
            raise ManifestError(
                path,
                f"{prefix} ('{calc_name}'): dependency '{arg_name}' "
                f"'params' must be a mapping",
            )

        dep_params: dict[str, Any] = {}
        for key, val in dep_params_raw.items():
            dep_params[key] = _parse_source_or_value(
                path, val, prefix, calc_name, arg_name, f"params.{key}", parameters
            )

        # --- frequency (optional) ---
        dep_frequency = dep_raw.get("frequency")
        if dep_frequency is not None:
            if not isinstance(dep_frequency, str) or dep_frequency not in _VALID_FREQUENCIES:
                raise ManifestError(
                    path,
                    f"{prefix} ('{calc_name}'): dependency '{arg_name}' "
                    f"'frequency' must be one of {sorted(_VALID_FREQUENCIES)}, "
                    f"got {dep_frequency!r}",
                )

        # --- align (optional) ---
        align: str | ParamRef | None = None
        align_raw = dep_raw.get("align")
        if align_raw is not None:
            if isinstance(align_raw, dict):
                # {param: name} reference
                if "param" not in align_raw:
                    raise ManifestError(
                        path,
                        f"{prefix} ('{calc_name}'): dependency '{arg_name}' "
                        f"align is a mapping but does not contain 'param' key",
                    )
                param_name = align_raw["param"]
                if not isinstance(param_name, str):
                    raise ManifestError(
                        path,
                        f"{prefix} ('{calc_name}'): dependency '{arg_name}' "
                        f"align {{param: ...}} value must be a string",
                    )
                if param_name not in parameters:
                    raise ManifestError(
                        path,
                        f"{prefix} ('{calc_name}'): dependency '{arg_name}' "
                        f"align references param '{param_name}' "
                        f"but no such parameter is declared",
                    )
                align = ParamRef(param_name)
            elif isinstance(align_raw, str):
                if align_raw not in _VALID_ALIGN_MODES:
                    raise ManifestError(
                        path,
                        f"{prefix} ('{calc_name}'): dependency '{arg_name}' "
                        f"has invalid align '{align_raw}' "
                        f"— must be one of {sorted(_VALID_ALIGN_MODES)}",
                    )
                align = align_raw
            else:
                raise ManifestError(
                    path,
                    f"{prefix} ('{calc_name}'): dependency '{arg_name}' "
                    f"'align' must be a string or {{param: name}}, "
                    f"got {type(align_raw).__name__}",
                )

        # --- as_of (optional, Step 16) ---
        as_of: str | date | None = None
        as_of_raw = dep_raw.get("as_of")
        if as_of_raw is not None:
            if isinstance(as_of_raw, str):
                if as_of_raw == "latest":
                    as_of = "latest"
                else:
                    try:
                        as_of = date.fromisoformat(as_of_raw)
                    except ValueError as exc:
                        raise ManifestError(
                            path,
                            f"{prefix} ('{calc_name}'): dependency '{arg_name}' "
                            f"'as_of' must be 'latest' or an ISO date "
                            f"(YYYY-MM-DD), got {as_of_raw!r}",
                        ) from exc
            elif isinstance(as_of_raw, date):
                as_of = as_of_raw
            else:
                raise ManifestError(
                    path,
                    f"{prefix} ('{calc_name}'): dependency '{arg_name}' "
                    f"'as_of' must be a string or date, "
                    f"got {type(as_of_raw).__name__}",
                )

        deps[arg_name] = DependencySpec(
            source=source,
            params=dep_params,
            frequency=dep_frequency,
            align=align,
            as_of=as_of,
        )

    return deps


def _parse_source_or_value(
    path: Path,
    raw: Any,
    prefix: str,
    calc_name: str,
    arg_name: str,
    field: str,
    parameters: dict[str, ParameterSpec],
) -> str | ParamRef | Any:
    """Parse a value that could be a literal or a ``{param: name}`` reference."""
    if isinstance(raw, dict):
        if "param" in raw:
            param_name = raw["param"]
            if not isinstance(param_name, str):
                raise ManifestError(
                    path,
                    f"{prefix} ('{calc_name}'): dependency '{arg_name}' "
                    f"{field} {{param: ...}} value must be a string",
                )
            if param_name not in parameters:
                raise ManifestError(
                    path,
                    f"{prefix} ('{calc_name}'): dependency '{arg_name}' "
                    f"{field} references param '{param_name}' "
                    f"but no such parameter is declared",
                )
            return ParamRef(param_name)
        raise ManifestError(
            path,
            f"{prefix} ('{calc_name}'): dependency '{arg_name}' "
            f"{field} is a mapping but does not contain 'param' key",
        )

    # Literal value (string, int, float, etc.)
    return raw


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _require_str(
    path: Path, mapping: dict[str, Any], key: str, *, section: str
) -> str:
    """Extract a required string field from a mapping."""
    value = mapping.get(key)
    if value is None:
        raise ManifestError(path, f"missing required field '{section}.{key}'")
    if not isinstance(value, str):
        raise ManifestError(
            path,
            f"'{section}.{key}' must be a string, got {type(value).__name__}",
        )
    return value
