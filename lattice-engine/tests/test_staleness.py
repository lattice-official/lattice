"""Unit tests for the StalenessManager and configuration loading."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from lattice_engine.core.staleness import StalenessConfig, StalenessManager


# ---------------------------------------------------------------------------
# StalenessConfig
# ---------------------------------------------------------------------------


class TestStalenessConfig:
    def test_valid_error_mode(self) -> None:
        cfg = StalenessConfig(max_age=timedelta(seconds=300), on_stale="error")
        assert cfg.on_stale == "error"
        assert cfg.max_age == timedelta(seconds=300)

    def test_valid_warn_mode(self) -> None:
        cfg = StalenessConfig(max_age=timedelta(minutes=10), on_stale="warn_and_use_eod")
        assert cfg.on_stale == "warn_and_use_eod"

    def test_invalid_on_stale_raises(self) -> None:
        with pytest.raises(ValueError, match="on_stale"):
            StalenessConfig(max_age=timedelta(seconds=60), on_stale="ignore")


# ---------------------------------------------------------------------------
# StalenessManager
# ---------------------------------------------------------------------------


class TestStalenessManager:
    def test_returns_default_when_no_override(self) -> None:
        default = StalenessConfig(timedelta(seconds=600), "warn_and_use_eod")
        mgr = StalenessManager(default=default)

        cfg = mgr.get_config("market_data:some_rate")
        assert cfg is default

    def test_returns_override_when_matched(self) -> None:
        default = StalenessConfig(timedelta(seconds=600), "warn_and_use_eod")
        override = StalenessConfig(timedelta(seconds=300), "error")
        mgr = StalenessManager(
            default=default,
            overrides={"market_data:aapl_close": override},
        )

        assert mgr.get_config("market_data:aapl_close") is override
        assert mgr.get_config("market_data:other") is default

    def test_default_property(self) -> None:
        default = StalenessConfig(timedelta(seconds=600), "warn_and_use_eod")
        mgr = StalenessManager(default=default)
        assert mgr.default is default


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


class TestLoadLiveDataConfig:
    def test_defaults_when_section_absent(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "lattice_config.yaml"
        cfg_file.write_text("database_url: sqlite://\n")

        from lattice_engine.config import load_live_data_config

        live_cfg = load_live_data_config(cfg_file)
        assert str(live_cfg.market_timezone) == "America/New_York"
        assert live_cfg.staleness_manager.default.max_age == timedelta(seconds=600)
        assert live_cfg.staleness_manager.default.on_stale == "warn_and_use_eod"

    def test_custom_timezone_and_staleness(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "lattice_config.yaml"
        cfg_file.write_text(
            "live_data:\n"
            "  market_timezone: Europe/London\n"
            "  staleness:\n"
            "    default:\n"
            "      max_age: 120\n"
            "      on_stale: error\n"
            "    overrides:\n"
            "      market_data:x:\n"
            "        max_age: 60\n"
            "        on_stale: warn_and_use_eod\n"
        )

        from lattice_engine.config import load_live_data_config

        live_cfg = load_live_data_config(cfg_file)
        assert str(live_cfg.market_timezone) == "Europe/London"
        assert live_cfg.staleness_manager.default.max_age == timedelta(seconds=120)
        assert live_cfg.staleness_manager.default.on_stale == "error"

        override = live_cfg.staleness_manager.get_config("market_data:x")
        assert override.max_age == timedelta(seconds=60)
        assert override.on_stale == "warn_and_use_eod"

    def test_invalid_timezone_raises(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "lattice_config.yaml"
        cfg_file.write_text(
            "live_data:\n"
            "  market_timezone: Not/A/Timezone\n"
        )

        from lattice_engine.config import load_live_data_config

        with pytest.raises(ValueError, match="invalid timezone"):
            load_live_data_config(cfg_file)

    def test_invalid_on_stale_raises(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "lattice_config.yaml"
        cfg_file.write_text(
            "live_data:\n"
            "  staleness:\n"
            "    default:\n"
            "      on_stale: ignore\n"
        )

        from lattice_engine.config import load_live_data_config

        with pytest.raises(ValueError, match="on_stale"):
            load_live_data_config(cfg_file)

    def test_negative_max_age_raises(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "lattice_config.yaml"
        cfg_file.write_text(
            "live_data:\n"
            "  staleness:\n"
            "    default:\n"
            "      max_age: -10\n"
        )

        from lattice_engine.config import load_live_data_config

        with pytest.raises(ValueError, match="positive"):
            load_live_data_config(cfg_file)
