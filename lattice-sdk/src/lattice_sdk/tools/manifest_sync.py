"""CI manifest sync tool — validates that ``calc_manifest.yaml`` matches
``@calculation`` decorators in the calc pack source code.

This tool lives in the SDK (not the engine) so it can be used in per-calc-pack
CI pipelines without depending on ``lattice-engine``.  It has its own
lightweight YAML reader — no shared code with the engine's manifest parser.

Usage::

    python -m lattice_sdk.tools.manifest_sync <package_name> <manifest_path>

Exit code 0 if manifest and code are in sync, 1 if discrepancies are found.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

from lattice_sdk.harness import discover_calculations
from lattice_sdk.metadata import CalcMetadata, extract_metadata


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate_manifest_sync(package_name: str, manifest_path: str) -> list[str]:
    """Compare ``@calculation`` decorators against ``calc_manifest.yaml``.

    Returns a list of human-readable discrepancy strings.
    Empty list means the manifest is in sync with the code.
    """
    code_calcs = _discover_code_calcs(package_name)
    manifest_calcs = _read_manifest_calcs(Path(manifest_path))

    errors: list[str] = []

    code_names = set(code_calcs.keys())
    manifest_names = set(manifest_calcs.keys())

    for name in sorted(code_names - manifest_names):
        errors.append(f"Decorated function '{name}' is not declared in the manifest")

    for name in sorted(manifest_names - code_names):
        errors.append(f"Manifest entry '{name}' has no matching @calculation function")

    for name in sorted(code_names & manifest_names):
        _compare_entry(name, code_calcs[name], manifest_calcs[name], errors)

    return errors


# ---------------------------------------------------------------------------
# Code-side discovery
# ---------------------------------------------------------------------------


def _discover_code_calcs(package_name: str) -> dict[str, dict[str, Any]]:
    """Discover decorated functions and return their metadata as dicts."""
    registry = discover_calculations(package_name)
    result: dict[str, dict[str, Any]] = {}
    for name, fn in registry.items():
        meta: CalcMetadata = extract_metadata(fn)
        result[name] = meta.to_dict()
    return result


# ---------------------------------------------------------------------------
# Manifest-side reader (lightweight, no engine dependency)
# ---------------------------------------------------------------------------


def _read_manifest_calcs(path: Path) -> dict[str, dict[str, Any]]:
    """Read calc_manifest.yaml and return calculation entries as normalized dicts.

    The returned dicts use the same shape as ``CalcMetadata.to_dict()`` so
    field-by-field comparison is straightforward.
    """
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        return {}

    calculations = raw.get("calculations", [])
    if not isinstance(calculations, list):
        return {}

    result: dict[str, dict[str, Any]] = {}
    for calc_raw in calculations:
        if not isinstance(calc_raw, dict) or "name" not in calc_raw:
            continue

        name = calc_raw["name"]
        result[name] = _normalize_manifest_entry(calc_raw)

    return result


def _normalize_lookback(raw: Any) -> dict[str, Any] | None:
    """Normalize a manifest lookback to ``{n, unit}`` form.

    Accepts a bare int (coerced to ``bd``) or a dict with ``n``/``unit``.
    """
    if raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool):
        return {"n": raw, "unit": "bd"}
    if isinstance(raw, dict) and "n" in raw:
        return {"n": int(raw["n"]), "unit": raw.get("unit", "bd")}
    return raw  # malformed — surfaces as a mismatch downstream


def _normalize_manifest_entry(raw: dict[str, Any]) -> dict[str, Any]:
    """Convert a raw manifest entry to the same dict shape as CalcMetadata.to_dict()."""
    # Dependencies: convert to {arg_name: {source: ..., params: ...}}
    deps: dict[str, Any] = {}
    for arg_name, dep_raw in (raw.get("dependencies") or {}).items():
        if not isinstance(dep_raw, dict):
            continue
        source = dep_raw.get("source")
        params = dep_raw.get("params", {})
        entry: dict[str, Any] = {
            "source": source,
            "params": params if isinstance(params, dict) else {},
        }
        if "frequency" in dep_raw:
            entry["frequency"] = dep_raw["frequency"]
        if "align" in dep_raw:
            entry["align"] = dep_raw["align"]
        if "as_of" in dep_raw:
            entry["as_of"] = dep_raw["as_of"]
        deps[arg_name] = entry

    # Parameters: convert to {param_name: {type: ..., required: ...}}
    params: dict[str, Any] = {}
    for param_name, param_raw in (raw.get("parameters") or {}).items():
        if not isinstance(param_raw, dict):
            continue
        params[param_name] = {
            "type": param_raw.get("type", "string"),
            "required": param_raw.get("required", True),
        }

    return {
        "name": raw["name"],
        "lookback": _normalize_lookback(raw.get("lookback")),
        "lookback_param": raw.get("lookback_param"),
        "description": raw.get("description", ""),
        "dependencies": deps,
        "parameters": params,
        "frequency": raw.get("frequency", "D"),
    }


# ---------------------------------------------------------------------------
# Field comparison
# ---------------------------------------------------------------------------


def _compare_entry(
    name: str,
    code: dict[str, Any],
    manifest: dict[str, Any],
    errors: list[str],
) -> None:
    """Compare a single calculation's code metadata against its manifest entry."""
    if code.get("lookback") != manifest.get("lookback"):
        errors.append(
            f"'{name}': lookback mismatch — "
            f"code={code.get('lookback')!r}, manifest={manifest.get('lookback')!r}"
        )

    if code.get("lookback_param") != manifest.get("lookback_param"):
        errors.append(
            f"'{name}': lookback_param mismatch — "
            f"code={code.get('lookback_param')!r}, manifest={manifest.get('lookback_param')!r}"
        )

    if code.get("frequency", "D") != manifest.get("frequency", "D"):
        errors.append(
            f"'{name}': frequency mismatch — "
            f"code={code.get('frequency')!r}, manifest={manifest.get('frequency')!r}"
        )

    _compare_parameters(name, code.get("parameters", {}), manifest.get("parameters", {}), errors)
    _compare_dependencies(name, code.get("dependencies", {}), manifest.get("dependencies", {}), errors)


def _compare_parameters(
    name: str,
    code_params: dict[str, Any],
    manifest_params: dict[str, Any],
    errors: list[str],
) -> None:
    code_names = set(code_params.keys())
    manifest_names = set(manifest_params.keys())

    for p in sorted(code_names - manifest_names):
        errors.append(f"'{name}': parameter '{p}' in code but not in manifest")

    for p in sorted(manifest_names - code_names):
        errors.append(f"'{name}': parameter '{p}' in manifest but not in code")

    for p in sorted(code_names & manifest_names):
        code_spec = code_params[p]
        manifest_spec = manifest_params[p]

        if code_spec.get("type") != manifest_spec.get("type"):
            errors.append(
                f"'{name}': parameter '{p}' type mismatch — "
                f"code='{code_spec.get('type')}', manifest='{manifest_spec.get('type')}'"
            )

        if code_spec.get("required") != manifest_spec.get("required"):
            errors.append(
                f"'{name}': parameter '{p}' required mismatch — "
                f"code={code_spec.get('required')}, manifest={manifest_spec.get('required')}"
            )


def _compare_dependencies(
    name: str,
    code_deps: dict[str, Any],
    manifest_deps: dict[str, Any],
    errors: list[str],
) -> None:
    code_names = set(code_deps.keys())
    manifest_names = set(manifest_deps.keys())

    for d in sorted(code_names - manifest_names):
        errors.append(f"'{name}': dependency '{d}' in code but not in manifest")

    for d in sorted(manifest_names - code_names):
        errors.append(f"'{name}': dependency '{d}' in manifest but not in code")

    for d in sorted(code_names & manifest_names):
        code_dep = code_deps[d]
        manifest_dep = manifest_deps[d]

        if code_dep.get("source") != manifest_dep.get("source"):
            errors.append(
                f"'{name}': dependency '{d}' source mismatch — "
                f"code={code_dep.get('source')!r}, manifest={manifest_dep.get('source')!r}"
            )

        if code_dep.get("params") != manifest_dep.get("params"):
            errors.append(
                f"'{name}': dependency '{d}' params mismatch — "
                f"code={code_dep.get('params')!r}, manifest={manifest_dep.get('params')!r}"
            )

        if code_dep.get("frequency") != manifest_dep.get("frequency"):
            errors.append(
                f"'{name}': dependency '{d}' frequency mismatch — "
                f"code={code_dep.get('frequency')!r}, manifest={manifest_dep.get('frequency')!r}"
            )

        if code_dep.get("align") != manifest_dep.get("align"):
            errors.append(
                f"'{name}': dependency '{d}' align mismatch — "
                f"code={code_dep.get('align')!r}, manifest={manifest_dep.get('align')!r}"
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point."""
    if len(sys.argv) != 3:
        print(
            "Usage: python -m lattice_sdk.tools.manifest_sync <package_name> <manifest_path>",
            file=sys.stderr,
        )
        sys.exit(2)

    package_name = sys.argv[1]
    manifest_path = sys.argv[2]

    errors = validate_manifest_sync(package_name, manifest_path)
    if errors:
        print(f"Manifest sync check FAILED — {len(errors)} discrepancy(ies):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        sys.exit(1)
    else:
        print("Manifest sync check passed.", file=sys.stderr)
        sys.exit(0)


if __name__ == "__main__":
    main()
