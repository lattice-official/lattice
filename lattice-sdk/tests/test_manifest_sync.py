"""Tests for the CI manifest sync tool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from lattice_sdk.tools.manifest_sync import validate_manifest_sync


# ---------------------------------------------------------------------------
# Helpers — create a calc pack with decorated functions + manifest
# ---------------------------------------------------------------------------


def _write_calc_pack(
    tmp_path: Path,
    package_name: str,
    functions: list[dict[str, Any]],
    manifest_calcs: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Create a minimal calc pack with decorated functions and a manifest.

    *functions* describes what the @calculation-decorated code looks like.
    *manifest_calcs* describes the manifest entries.  If None, the manifest
    is auto-generated from *functions* (perfect sync).

    Returns (importable_package_name, manifest_path).
    """
    pkg_dir = tmp_path / package_name
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("")

    # Build the Python source for decorated functions
    lines = [
        "from lattice_sdk import calculation, Dep, Param\n",
    ]
    for fn in functions:
        lines.append(_build_function_source(fn))

    (pkg_dir / "calcs.py").write_text("\n".join(lines))

    # Build manifest
    if manifest_calcs is None:
        manifest_calcs = [_fn_to_manifest_entry(fn) for fn in functions]

    manifest = {
        "calc_pack": {
            "name": f"{package_name}-pack",
            "package": package_name,
            "version": "1.0.0",
        },
        "calculations": manifest_calcs,
    }
    manifest_path = tmp_path / "calc_manifest.yaml"
    manifest_path.write_text(yaml.dump(manifest, sort_keys=False))

    # Make the package importable
    import sys

    if str(tmp_path) not in sys.path:
        sys.path.insert(0, str(tmp_path))

    return package_name, str(manifest_path)


def _build_function_source(fn: dict[str, Any]) -> str:
    """Build Python source for a single @calculation-decorated function."""
    name = fn["name"]
    lookback = fn.get("lookback")
    lookback_param = fn.get("lookback_param")
    deps = fn.get("dependencies", {})
    params = fn.get("parameters", {})
    description = fn.get("description", "")

    # Build decorator args
    dec_args = []
    if lookback is not None:
        dec_args.append(f"lookback={lookback}")
    if lookback_param is not None:
        dec_args.append(f'lookback_param="{lookback_param}"')
    if description:
        dec_args.append(f'description="{description}"')

    decorator = f"@calculation({', '.join(dec_args)})" if dec_args else "@calculation()"

    # Build function signature
    sig_parts = []
    for arg_name, dep_info in deps.items():
        source = dep_info["source"]
        dep_params = dep_info.get("params", {})

        if isinstance(source, dict) and "param" in source:
            source_str = f'Param("{source["param"]}")'
        else:
            source_str = f'"{source}"'

        kw_parts = []
        for k, v in dep_params.items():
            if isinstance(v, dict) and "param" in v:
                kw_parts.append(f'{k}=Param("{v["param"]}")')
            else:
                kw_parts.append(f"{k}={v!r}")

        dep_str = f"Dep(source={source_str}"
        if kw_parts:
            dep_str += ", " + ", ".join(kw_parts)
        dep_str += ")"

        sig_parts.append(f"    {arg_name}: object = {dep_str},")

    for param_name, param_info in params.items():
        # Skip params that are already covered by deps
        if param_name in deps:
            continue
        ptype = param_info.get("type", "string")
        annotation = {"string": "str", "int": "int", "float": "float", "bool": "bool"}.get(
            ptype, "str"
        )
        sig_parts.append(f'    {param_name}: {annotation} = Param("{param_name}"),')

    sig = "\n".join(sig_parts)
    if sig:
        sig = "\n" + sig + "\n"

    return f"""
{decorator}
def {name}({sig}) -> object:
    \"\"\"{description}\"\"\"
    return None
"""


def _fn_to_manifest_entry(fn: dict[str, Any]) -> dict[str, Any]:
    """Convert a function description to the equivalent manifest YAML entry."""
    entry: dict[str, Any] = {"name": fn["name"]}
    if fn.get("description"):
        entry["description"] = fn["description"]
    if fn.get("lookback") is not None:
        entry["lookback"] = fn["lookback"]
    if fn.get("lookback_param") is not None:
        entry["lookback_param"] = fn["lookback_param"]
    if fn.get("dependencies"):
        entry["dependencies"] = fn["dependencies"]
    if fn.get("parameters"):
        entry["parameters"] = fn["parameters"]
    return entry


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestManifestSync:
    def test_sync_passes_when_aligned(self, tmp_path: Path) -> None:
        pkg, manifest = _write_calc_pack(
            tmp_path,
            "sync_ok",
            [
                {
                    "name": "simple_calc",
                    "description": "A simple calc",
                    "lookback": 20,
                    "parameters": {
                        "factor": {"type": "float", "required": True},
                    },
                },
            ],
        )
        errors = validate_manifest_sync(pkg, manifest)
        assert errors == []

    def test_function_missing_from_manifest(self, tmp_path: Path) -> None:
        functions = [
            {"name": "calc_a", "description": "A"},
            {"name": "calc_b", "description": "B"},
        ]
        # Manifest only has calc_a
        manifest_calcs = [_fn_to_manifest_entry(functions[0])]

        pkg, manifest = _write_calc_pack(
            tmp_path, "missing_from_manifest", functions, manifest_calcs
        )
        errors = validate_manifest_sync(pkg, manifest)
        assert len(errors) == 1
        assert "calc_b" in errors[0]
        assert "not declared in the manifest" in errors[0]

    def test_extra_in_manifest(self, tmp_path: Path) -> None:
        functions = [{"name": "calc_a", "description": "A"}]
        manifest_calcs = [
            _fn_to_manifest_entry(functions[0]),
            {"name": "phantom_calc", "description": "Not in code"},
        ]

        pkg, manifest = _write_calc_pack(
            tmp_path, "extra_in_manifest", functions, manifest_calcs
        )
        errors = validate_manifest_sync(pkg, manifest)
        assert len(errors) == 1
        assert "phantom_calc" in errors[0]
        assert "no matching @calculation" in errors[0]

    def test_lookback_mismatch(self, tmp_path: Path) -> None:
        functions = [{"name": "my_calc", "description": "X", "lookback": 20}]
        manifest_calcs = [{"name": "my_calc", "description": "X", "lookback": 30}]

        pkg, manifest = _write_calc_pack(
            tmp_path, "lb_mismatch", functions, manifest_calcs
        )
        errors = validate_manifest_sync(pkg, manifest)
        assert any("lookback mismatch" in e for e in errors)

    def test_parameter_type_mismatch(self, tmp_path: Path) -> None:
        functions = [
            {
                "name": "typed_calc",
                "description": "X",
                "parameters": {"window": {"type": "int", "required": True}},
            }
        ]
        manifest_calcs = [
            {
                "name": "typed_calc",
                "description": "X",
                "parameters": {"window": {"type": "float", "required": True}},
            }
        ]

        pkg, manifest = _write_calc_pack(
            tmp_path, "type_mismatch", functions, manifest_calcs
        )
        errors = validate_manifest_sync(pkg, manifest)
        assert any("type mismatch" in e for e in errors)

    def test_dependency_source_mismatch(self, tmp_path: Path) -> None:
        functions = [
            {
                "name": "dep_calc",
                "description": "X",
                "dependencies": {
                    "data": {"source": "market_data:series_a"},
                },
            }
        ]
        manifest_calcs = [
            {
                "name": "dep_calc",
                "description": "X",
                "dependencies": {
                    "data": {"source": "market_data:series_b"},
                },
            }
        ]

        pkg, manifest = _write_calc_pack(
            tmp_path, "dep_mismatch", functions, manifest_calcs
        )
        errors = validate_manifest_sync(pkg, manifest)
        assert any("source mismatch" in e for e in errors)

    def test_dynamic_dep_sync(self, tmp_path: Path) -> None:
        """Dynamic source (Param ref) should match when both sides agree."""
        functions = [
            {
                "name": "dynamic_calc",
                "description": "X",
                "dependencies": {
                    "data": {"source": {"param": "source"}},
                },
                "parameters": {
                    "source": {"type": "string", "required": True},
                },
            }
        ]
        pkg, manifest = _write_calc_pack(tmp_path, "dynamic_sync", functions)
        errors = validate_manifest_sync(pkg, manifest)
        assert errors == []
