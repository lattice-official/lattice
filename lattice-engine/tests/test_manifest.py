"""Tests for calc_manifest.yaml parsing."""

from __future__ import annotations

from pathlib import Path

import pytest

from lattice_engine.registry.manifest import ManifestError, parse_manifest
from lattice_engine.registry.models import (
    CalcPackInfo,
    CalculationEntry,
    DependencySpec,
    ParamRef,
    ParameterSpec,
)

FIXTURES = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# Valid manifests
# ---------------------------------------------------------------------------


class TestValidManifest:
    def test_parse_full_manifest(self) -> None:
        pack_info, entries = parse_manifest(FIXTURES / "valid_manifest.yaml")

        assert isinstance(pack_info, CalcPackInfo)
        assert pack_info.name == "test-pack"
        assert pack_info.package == "test_pack"
        assert pack_info.version == "1.0.0"
        assert pack_info.requires_python == ">=3.13"

        assert len(entries) == 4
        names = [e.name for e in entries]
        assert names == ["rolling_mean", "realized_vol", "simple_calc", "mixed_dep"]

    def test_rolling_mean_entry(self) -> None:
        _, entries = parse_manifest(FIXTURES / "valid_manifest.yaml")
        rm = entries[0]

        assert rm.name == "rolling_mean"
        assert rm.description == "Rolling arithmetic mean over a configurable window"
        assert rm.lookback is None
        assert rm.lookback_param == "window"
        assert rm.calc_pack == "test-pack"

        # Dependencies
        assert "data" in rm.dependencies
        dep = rm.dependencies["data"]
        assert isinstance(dep.source, ParamRef)
        assert dep.source.param_name == "source"
        assert dep.params == {}

        # Parameters
        assert "source" in rm.parameters
        assert rm.parameters["source"] == ParameterSpec(type="string", required=True)
        assert "window" in rm.parameters
        assert rm.parameters["window"] == ParameterSpec(type="int", required=True)

    def test_realized_vol_entry(self) -> None:
        _, entries = parse_manifest(FIXTURES / "valid_manifest.yaml")
        rv = entries[1]

        from lattice_sdk.descriptors import Lookback

        assert rv.name == "realized_vol"
        assert rv.lookback == Lookback(252, "bd")
        assert rv.lookback_param is None

        dep = rv.dependencies["rates"]
        assert dep.source == "market_data:aapl_close"
        assert dep.params == {}
        assert rv.parameters == {}

    def test_simple_calc_no_dependencies(self) -> None:
        _, entries = parse_manifest(FIXTURES / "valid_manifest.yaml")
        sc = entries[2]

        assert sc.name == "simple_calc"
        assert sc.dependencies == {}
        assert "factor" in sc.parameters
        assert sc.parameters["factor"] == ParameterSpec(type="float", required=True)

    def test_mixed_dep_literal_and_param_ref(self) -> None:
        _, entries = parse_manifest(FIXTURES / "valid_manifest.yaml")
        md = entries[3]

        dep = md.dependencies["upstream"]
        assert dep.source == "rolling_mean"
        assert isinstance(dep.params["source"], ParamRef)
        assert dep.params["source"].param_name == "input_source"
        assert dep.params["window"] == 20

    def test_minimal_manifest(self) -> None:
        pack_info, entries = parse_manifest(FIXTURES / "valid_manifest_minimal.yaml")

        assert pack_info.name == "minimal-pack"
        assert pack_info.package == "minimal_pack"
        assert pack_info.version == "0.1.0"
        assert pack_info.requires_python is None
        assert entries == []

    def test_no_requires_python(self) -> None:
        pack_info, entries = parse_manifest(
            FIXTURES / "valid_manifest_no_requires_python.yaml"
        )

        from lattice_sdk.descriptors import Lookback

        assert pack_info.requires_python is None
        assert len(entries) == 1
        assert entries[0].lookback == Lookback(10, "bd")

    def test_params_default_to_empty_dict(self) -> None:
        """When 'params' is omitted from a dependency, it defaults to {}."""
        _, entries = parse_manifest(FIXTURES / "valid_manifest.yaml")
        rv = entries[1]  # realized_vol — dep has no params key in YAML
        assert rv.dependencies["rates"].params == {}

    def test_all_entries_have_calc_pack_set(self) -> None:
        _, entries = parse_manifest(FIXTURES / "valid_manifest.yaml")
        for entry in entries:
            assert entry.calc_pack == "test-pack"


# ---------------------------------------------------------------------------
# Invalid manifests
# ---------------------------------------------------------------------------


class TestInvalidManifest:
    def test_nonexistent_file(self) -> None:
        with pytest.raises(FileNotFoundError):
            parse_manifest(FIXTURES / "does_not_exist.yaml")

    def test_calc_pack_as_string(self) -> None:
        with pytest.raises(ManifestError, match="calc_pack must be a mapping"):
            parse_manifest(FIXTURES / "invalid_calc_pack_string.yaml")

    def test_missing_required_fields(self) -> None:
        with pytest.raises(ManifestError, match="missing required field"):
            parse_manifest(FIXTURES / "invalid_missing_fields.yaml")

    def test_both_lookback_and_lookback_param(self) -> None:
        with pytest.raises(ManifestError, match="mutually exclusive"):
            parse_manifest(FIXTURES / "invalid_both_lookback.yaml")

    def test_invalid_calc_name(self) -> None:
        with pytest.raises(ManifestError, match="invalid calculation name"):
            parse_manifest(FIXTURES / "invalid_bad_name.yaml")

    def test_missing_param_reference(self) -> None:
        with pytest.raises(ManifestError, match="references param 'source'"):
            parse_manifest(FIXTURES / "invalid_missing_param.yaml")

    def test_invalid_param_type(self) -> None:
        with pytest.raises(ManifestError, match="invalid type 'list'"):
            parse_manifest(FIXTURES / "invalid_param_type.yaml")

    def test_lookback_param_not_declared(self) -> None:
        with pytest.raises(ManifestError, match="lookback_param 'window'.*not declared"):
            parse_manifest(FIXTURES / "invalid_lookback_param_undeclared.yaml")

    def test_duplicate_names_within_manifest(self) -> None:
        with pytest.raises(ManifestError, match="duplicate calculation name 'my_calc'"):
            parse_manifest(FIXTURES / "invalid_duplicate_names.yaml")

    def test_missing_source_in_dependency(self) -> None:
        with pytest.raises(ManifestError, match="missing required field 'source'"):
            parse_manifest(FIXTURES / "invalid_missing_source.yaml")

    def test_invalid_yaml(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.yaml"
        bad.write_text(": : : not valid yaml [")
        with pytest.raises(ManifestError, match="invalid YAML"):
            parse_manifest(bad)

    def test_non_mapping_root(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.yaml"
        bad.write_text("- just\n- a\n- list\n")
        with pytest.raises(ManifestError, match="must be a YAML mapping"):
            parse_manifest(bad)

    def test_negative_lookback(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.yaml"
        bad.write_text(
            "calc_pack:\n"
            "  name: neg\n"
            "  package: neg\n"
            "  version: '1.0'\n"
            "calculations:\n"
            "  - name: bad\n"
            "    lookback: -5\n"
        )
        with pytest.raises(ManifestError, match="non-negative"):
            parse_manifest(bad)

    def test_lookback_zero_is_valid(self, tmp_path: Path) -> None:
        from lattice_sdk.descriptors import Lookback

        good = tmp_path / "good.yaml"
        good.write_text(
            "calc_pack:\n"
            "  name: z\n"
            "  package: z\n"
            "  version: '1.0'\n"
            "calculations:\n"
            "  - name: zero\n"
            "    lookback: 0\n"
        )
        _, entries = parse_manifest(good)
        assert entries[0].lookback == Lookback(0, "bd")

    def test_lookback_bool_rejected(self, tmp_path: Path) -> None:
        """YAML true/false are booleans, not integers — should be rejected."""
        bad = tmp_path / "bad.yaml"
        bad.write_text(
            "calc_pack:\n"
            "  name: b\n"
            "  package: b\n"
            "  version: '1.0'\n"
            "calculations:\n"
            "  - name: boolish\n"
            "    lookback: true\n"
        )
        with pytest.raises(ManifestError, match="non-negative|got boolean"):
            parse_manifest(bad)


# ---------------------------------------------------------------------------
# to_dict round-trips
# ---------------------------------------------------------------------------


class TestToDict:
    def test_calculation_entry_to_dict(self) -> None:
        _, entries = parse_manifest(FIXTURES / "valid_manifest.yaml")
        rm = entries[0]
        d = rm.to_dict()

        assert d["name"] == "rolling_mean"
        assert d["lookback"] is None
        assert d["lookback_param"] == "window"
        assert d["calc_pack"] == "test-pack"
        assert d["dependencies"]["data"]["source"] == {"param": "source"}
        assert d["parameters"]["window"] == {"type": "int", "required": True}

    def test_mixed_dep_to_dict(self) -> None:
        _, entries = parse_manifest(FIXTURES / "valid_manifest.yaml")
        md = entries[3]
        d = md.to_dict()

        dep = d["dependencies"]["upstream"]
        assert dep["source"] == "rolling_mean"
        assert dep["params"]["source"] == {"param": "input_source"}
        assert dep["params"]["window"] == 20

    def test_calc_pack_info_to_dict(self) -> None:
        pack_info, _ = parse_manifest(FIXTURES / "valid_manifest.yaml")
        d = pack_info.to_dict()

        assert d == {
            "name": "test-pack",
            "package": "test_pack",
            "version": "1.0.0",
            "requires_python": ">=3.13",
        }


# ---------------------------------------------------------------------------
# Align field
# ---------------------------------------------------------------------------


class TestAlignParsing:
    def test_parse_align_string_values(self) -> None:
        _, entries = parse_manifest(FIXTURES / "valid_manifest_align.yaml")
        spread = entries[0]
        assert spread.dependencies["series_a"].align == "inner"
        assert spread.dependencies["series_b"].align == "inner"

    def test_parse_mixed_align(self) -> None:
        _, entries = parse_manifest(FIXTURES / "valid_manifest_align.yaml")
        rvm = entries[1]  # rate_vs_macro
        assert rvm.dependencies["rate"].align == "inner"
        assert rvm.dependencies["macro"].align == "asof"

    def test_parse_align_param_ref(self) -> None:
        _, entries = parse_manifest(FIXTURES / "valid_manifest_align.yaml")
        diff = entries[2]  # configurable_diff
        assert isinstance(diff.dependencies["a"].align, ParamRef)
        assert diff.dependencies["a"].align.param_name == "align_mode"

    def test_align_default_none_when_omitted(self) -> None:
        _, entries = parse_manifest(FIXTURES / "valid_manifest_align.yaml")
        no_align = entries[3]  # no_align
        assert no_align.dependencies["data"].align is None

    def test_existing_manifest_has_no_align(self) -> None:
        """Existing manifests without align continue to parse correctly."""
        _, entries = parse_manifest(FIXTURES / "valid_manifest.yaml")
        for entry in entries:
            for dep in entry.dependencies.values():
                assert dep.align is None

    def test_invalid_align_value(self) -> None:
        with pytest.raises(ManifestError, match="invalid align 'outer'"):
            parse_manifest(FIXTURES / "invalid_align_value.yaml")

    def test_invalid_align_param_undeclared(self) -> None:
        with pytest.raises(ManifestError, match="references param 'missing_param'"):
            parse_manifest(FIXTURES / "invalid_align_param_undeclared.yaml")

    def test_align_to_dict_string(self) -> None:
        _, entries = parse_manifest(FIXTURES / "valid_manifest_align.yaml")
        d = entries[0].dependencies["series_a"].to_dict()
        assert d["align"] == "inner"

    def test_align_to_dict_param_ref(self) -> None:
        _, entries = parse_manifest(FIXTURES / "valid_manifest_align.yaml")
        d = entries[2].dependencies["a"].to_dict()
        assert d["align"] == {"param": "align_mode"}

    def test_align_to_dict_omitted_when_none(self) -> None:
        _, entries = parse_manifest(FIXTURES / "valid_manifest_align.yaml")
        d = entries[3].dependencies["data"].to_dict()
        assert "align" not in d
