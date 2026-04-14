"""Tests for core data provider factory and config parsing."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from lattice_engine.config import CoreDataProviderConfig, load_core_data_configs
from lattice_engine.core.errors import ConfigurationError
from lattice_engine.core.factory import create_registry


# ---------------------------------------------------------------------------
# Config parsing tests
# ---------------------------------------------------------------------------

class TestLoadCoreDataConfigs:
    def test_parses_valid_config(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        cfg_file = tmp_path / "lattice_config.yaml"
        cfg_file.write_text(yaml.dump({
            "core_data": {
                "providers": [
                    {"type": "csv", "prefix": "market_data", "params": {"data_dir": "./data"}}
                ]
            }
        }))
        configs = load_core_data_configs(cfg_file)
        assert len(configs) == 1
        assert configs[0].type == "csv"
        assert configs[0].prefix == "market_data"
        # data_dir should be resolved relative to config file parent
        assert configs[0].params["data_dir"] == str((tmp_path / "data").resolve())

    def test_empty_core_data_returns_empty(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "lattice_config.yaml"
        cfg_file.write_text(yaml.dump({"calc_packs": []}))
        assert load_core_data_configs(cfg_file) == []

    def test_missing_providers_returns_empty(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "lattice_config.yaml"
        cfg_file.write_text(yaml.dump({"core_data": {}}))
        assert load_core_data_configs(cfg_file) == []

    def test_invalid_type_raises(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "lattice_config.yaml"
        cfg_file.write_text(yaml.dump({
            "core_data": {
                "providers": [
                    {"type": "bloomberg", "prefix": "mkt", "params": {}}
                ]
            }
        }))
        with pytest.raises(ValueError, match="type must be one of"):
            load_core_data_configs(cfg_file)

    def test_missing_type_raises(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "lattice_config.yaml"
        cfg_file.write_text(yaml.dump({
            "core_data": {
                "providers": [{"prefix": "mkt", "params": {}}]
            }
        }))
        with pytest.raises(ValueError, match="missing required field"):
            load_core_data_configs(cfg_file)

    def test_missing_prefix_raises(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "lattice_config.yaml"
        cfg_file.write_text(yaml.dump({
            "core_data": {
                "providers": [{"type": "csv", "params": {}}]
            }
        }))
        with pytest.raises(ValueError, match="missing required field"):
            load_core_data_configs(cfg_file)

    def test_params_defaults_to_empty_dict(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "lattice_config.yaml"
        cfg_file.write_text(yaml.dump({
            "core_data": {
                "providers": [{"type": "csv", "prefix": "mkt"}]
            }
        }))
        configs = load_core_data_configs(cfg_file)
        assert configs[0].params == {}

    def test_non_mapping_entry_raises(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "lattice_config.yaml"
        cfg_file.write_text(yaml.dump({
            "core_data": {"providers": ["not a mapping"]}
        }))
        with pytest.raises(ValueError, match="must be a mapping"):
            load_core_data_configs(cfg_file)

    def test_relative_data_dir_resolved(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "lattice_config.yaml"
        cfg_file.write_text(yaml.dump({
            "core_data": {
                "providers": [
                    {"type": "csv", "prefix": "p", "params": {"data_dir": "../sibling"}}
                ]
            }
        }))
        configs = load_core_data_configs(cfg_file)
        assert configs[0].params["data_dir"] == str((tmp_path / ".." / "sibling").resolve())


# ---------------------------------------------------------------------------
# Factory tests
# ---------------------------------------------------------------------------

class TestCreateRegistry:
    def test_creates_working_registry(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "rate.csv").write_text("date,value\n2024-01-02,1.0\n")

        configs = [
            CoreDataProviderConfig(type="csv", prefix="test", params={"data_dir": str(data_dir)})
        ]
        registry = create_registry(configs)
        assert registry.get_prefixes() == ["test"]
        assert registry.is_core_data("test:rate")

    def test_unknown_type_raises_configuration_error(self) -> None:
        configs = [
            CoreDataProviderConfig(type="bloomberg", prefix="mkt", params={})
        ]
        with pytest.raises(ConfigurationError, match="Unknown provider type"):
            create_registry(configs)

    def test_multiple_providers(self, tmp_path: Path) -> None:
        for name in ["a", "b"]:
            d = tmp_path / name
            d.mkdir()
            (d / "x.csv").write_text("date,value\n2024-01-02,1.0\n")

        configs = [
            CoreDataProviderConfig(type="csv", prefix="a", params={"data_dir": str(tmp_path / "a")}),
            CoreDataProviderConfig(type="csv", prefix="b", params={"data_dir": str(tmp_path / "b")}),
        ]
        registry = create_registry(configs)
        assert sorted(registry.get_prefixes()) == ["a", "b"]

    def test_empty_config_returns_empty_registry(self) -> None:
        registry = create_registry([])
        assert registry.get_prefixes() == []
