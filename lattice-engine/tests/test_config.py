"""Tests for engine configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from lattice_engine.config import CalcPackConfig, load_calc_pack_configs


class TestLoadCalcPackConfigs:
    def test_load_valid_config(self, tmp_path: Path) -> None:
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "calc_packs:\n"
            "  - name: pack-a\n"
            "    path: /opt/lattice/pack-a\n"
            "    python: /opt/lattice/pack-a/.venv/bin/python\n"
            "    max_workers: 3\n"
            "    restart_policy: on_failure\n"
            "  - name: pack-b\n"
            "    path: /opt/lattice/pack-b\n"
            "    python: /opt/lattice/pack-b/.venv/bin/python\n"
        )
        configs = load_calc_pack_configs(cfg)

        assert len(configs) == 2

        assert configs[0].name == "pack-a"
        assert configs[0].path == "/opt/lattice/pack-a"
        assert configs[0].python == "/opt/lattice/pack-a/.venv/bin/python"
        assert configs[0].max_workers == 3
        assert configs[0].restart_policy == "on_failure"

        assert configs[1].name == "pack-b"
        assert configs[1].max_workers == 1  # default
        assert configs[1].restart_policy == "always"  # default

    def test_empty_calc_packs(self, tmp_path: Path) -> None:
        cfg = tmp_path / "config.yaml"
        cfg.write_text("calc_packs: []\n")
        assert load_calc_pack_configs(cfg) == []

    def test_missing_calc_packs_key(self, tmp_path: Path) -> None:
        cfg = tmp_path / "config.yaml"
        cfg.write_text("database_url: postgresql://x\n")
        assert load_calc_pack_configs(cfg) == []

    def test_missing_required_field(self, tmp_path: Path) -> None:
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "calc_packs:\n"
            "  - name: broken\n"
            "    path: /some/path\n"
            "    # missing python\n"
        )
        with pytest.raises(ValueError, match="missing required field"):
            load_calc_pack_configs(cfg)

    def test_invalid_restart_policy(self, tmp_path: Path) -> None:
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "calc_packs:\n"
            "  - name: bad-policy\n"
            "    path: /p\n"
            "    python: /p/python\n"
            "    restart_policy: sometimes\n"
        )
        with pytest.raises(ValueError, match="restart_policy"):
            load_calc_pack_configs(cfg)

    def test_invalid_max_workers(self, tmp_path: Path) -> None:
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "calc_packs:\n"
            "  - name: bad-workers\n"
            "    path: /p\n"
            "    python: /p/python\n"
            "    max_workers: 0\n"
        )
        with pytest.raises(ValueError, match="max_workers"):
            load_calc_pack_configs(cfg)

    def test_nonexistent_file(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_calc_pack_configs(Path("/nonexistent/config.yaml"))

    def test_frozen_dataclass(self, tmp_path: Path) -> None:
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "calc_packs:\n"
            "  - name: pack\n"
            "    path: /p\n"
            "    python: /p/python\n"
        )
        configs = load_calc_pack_configs(cfg)
        with pytest.raises(AttributeError):
            configs[0].name = "changed"  # type: ignore[misc]
