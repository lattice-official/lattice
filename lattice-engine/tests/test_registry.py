"""Tests for the FunctionRegistry."""

from __future__ import annotations

from pathlib import Path

import pytest

from lattice_engine.registry.models import ParamRef, ParameterSpec
from lattice_engine.registry.registry import FunctionRegistry, RegistryError

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def registry() -> FunctionRegistry:
    return FunctionRegistry()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


class TestLoadCalcPack:
    def test_load_single_pack(self, registry: FunctionRegistry) -> None:
        registry.load_calc_pack(FIXTURES / "valid_manifest.yaml", "test-pack")

        assert len(registry.list_all()) == 4
        rm = registry.get("rolling_mean")
        assert rm is not None
        assert rm.calc_pack == "test-pack"

    def test_load_minimal_pack(self, registry: FunctionRegistry) -> None:
        registry.load_calc_pack(FIXTURES / "valid_manifest_minimal.yaml", "minimal-pack")
        assert registry.list_all() == []

    def test_load_multiple_packs(self, registry: FunctionRegistry) -> None:
        registry.load_calc_pack(FIXTURES / "valid_manifest.yaml", "test-pack")
        registry.load_calc_pack(
            FIXTURES / "valid_manifest_second_pack.yaml", "second-pack"
        )

        all_entries = registry.list_all()
        assert len(all_entries) == 6  # 4 from first + 2 from second

    def test_name_mismatch_raises(self, registry: FunctionRegistry) -> None:
        with pytest.raises(RegistryError, match="expects 'wrong-name'"):
            registry.load_calc_pack(FIXTURES / "valid_manifest.yaml", "wrong-name")

    def test_duplicate_name_across_packs(self, registry: FunctionRegistry) -> None:
        """Load two packs that both define the same calc name."""
        registry.load_calc_pack(FIXTURES / "valid_manifest.yaml", "test-pack")

        # Create a temporary manifest that reuses 'rolling_mean'
        import tempfile

        content = (
            "calc_pack:\n"
            "  name: conflict-pack\n"
            "  package: conflict_pack\n"
            "  version: '1.0.0'\n"
            "calculations:\n"
            "  - name: rolling_mean\n"
            "    description: 'Duplicate!'\n"
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(content)
            f.flush()
            with pytest.raises(RegistryError, match="Duplicate calculation name 'rolling_mean'"):
                registry.load_calc_pack(Path(f.name), "conflict-pack")


# ---------------------------------------------------------------------------
# Querying
# ---------------------------------------------------------------------------


class TestQuerying:
    def test_get_returns_none_for_unknown(self, registry: FunctionRegistry) -> None:
        assert registry.get("nonexistent") is None

    def test_get_returns_correct_entry(self, registry: FunctionRegistry) -> None:
        from lattice_sdk.descriptors import Lookback

        registry.load_calc_pack(FIXTURES / "valid_manifest.yaml", "test-pack")

        entry = registry.get("realized_vol")
        assert entry is not None
        assert entry.lookback == Lookback(252, "bd")
        assert entry.calc_pack == "test-pack"

    def test_list_all_empty(self, registry: FunctionRegistry) -> None:
        assert registry.list_all() == []

    def test_get_by_calc_pack(self, registry: FunctionRegistry) -> None:
        registry.load_calc_pack(FIXTURES / "valid_manifest.yaml", "test-pack")
        registry.load_calc_pack(
            FIXTURES / "valid_manifest_second_pack.yaml", "second-pack"
        )

        test_entries = registry.get_by_calc_pack("test-pack")
        assert len(test_entries) == 4
        assert all(e.calc_pack == "test-pack" for e in test_entries)

        second_entries = registry.get_by_calc_pack("second-pack")
        assert len(second_entries) == 2
        assert all(e.calc_pack == "second-pack" for e in second_entries)

    def test_get_by_calc_pack_unknown(self, registry: FunctionRegistry) -> None:
        assert registry.get_by_calc_pack("unknown") == []

    def test_get_calc_pack_info(self, registry: FunctionRegistry) -> None:
        registry.load_calc_pack(FIXTURES / "valid_manifest.yaml", "test-pack")

        info = registry.get_calc_pack_info("test-pack")
        assert info is not None
        assert info.name == "test-pack"
        assert info.package == "test_pack"
        assert info.version == "1.0.0"
        assert info.requires_python == ">=3.13"

    def test_get_calc_pack_info_unknown(self, registry: FunctionRegistry) -> None:
        assert registry.get_calc_pack_info("unknown") is None

    def test_list_calc_packs(self, registry: FunctionRegistry) -> None:
        registry.load_calc_pack(FIXTURES / "valid_manifest.yaml", "test-pack")
        registry.load_calc_pack(
            FIXTURES / "valid_manifest_second_pack.yaml", "second-pack"
        )
        assert sorted(registry.list_calc_packs()) == ["second-pack", "test-pack"]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_validate_passes_with_known_dependencies(
        self, registry: FunctionRegistry
    ) -> None:
        """mixed_dep depends on rolling_mean — both in the same pack."""
        registry.load_calc_pack(FIXTURES / "valid_manifest.yaml", "test-pack")
        registry.validate()  # should not raise

    def test_validate_passes_with_core_data_source(
        self, registry: FunctionRegistry
    ) -> None:
        """realized_vol depends on 'market_data:aapl_close' — colon convention."""
        registry.load_calc_pack(FIXTURES / "valid_manifest.yaml", "test-pack")
        registry.validate()  # should not raise

    def test_validate_passes_cross_pack_dependency(
        self, registry: FunctionRegistry
    ) -> None:
        """beta_calc in second-pack depends on rolling_mean in test-pack."""
        registry.load_calc_pack(FIXTURES / "valid_manifest.yaml", "test-pack")
        registry.load_calc_pack(
            FIXTURES / "valid_manifest_second_pack.yaml", "second-pack"
        )
        registry.validate()  # should not raise

    def test_validate_fails_for_unknown_dependency(
        self, registry: FunctionRegistry
    ) -> None:
        """Load second-pack without test-pack — beta_calc depends on rolling_mean."""
        registry.load_calc_pack(
            FIXTURES / "valid_manifest_second_pack.yaml", "second-pack"
        )
        with pytest.raises(RegistryError, match="unknown source 'rolling_mean'"):
            registry.validate()

    def test_validate_skips_dynamic_dependencies(
        self, registry: FunctionRegistry
    ) -> None:
        """rolling_mean has Dep(source=Param('source')) — should not be validated."""
        registry.load_calc_pack(FIXTURES / "valid_manifest.yaml", "test-pack")
        rm = registry.get("rolling_mean")
        assert rm is not None
        assert isinstance(rm.dependencies["data"].source, ParamRef)
        registry.validate()  # should not raise

    def test_validate_empty_registry(self, registry: FunctionRegistry) -> None:
        registry.validate()  # no entries, no errors
