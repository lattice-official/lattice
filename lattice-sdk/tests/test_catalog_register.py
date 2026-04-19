"""Tests for the catalog_register helper (pure-Python payload builder)."""

import pytest

from lattice_sdk.tools.catalog_register import build_derived_entry, _parse_params


class TestBuildDerivedEntry:
    def test_minimum_fields(self) -> None:
        payload = build_derived_entry(
            symbol="US.CPI.YOY",
            calc="yoy",
            params={"source": "macro:us_cpi_hl", "mode": "pct"},
        )
        assert payload["symbol"] == "US.CPI.YOY"
        assert payload["kind"] == "derived"
        assert payload["calc"] == "yoy"
        assert payload["params"] == {"source": "macro:us_cpi_hl", "mode": "pct"}
        assert payload["canonical"] is False
        assert payload["batch_enabled"] is False
        # Optional fields not supplied -> not in payload.
        assert "concept" not in payload
        assert "country" not in payload

    def test_full_dimensional_fields(self) -> None:
        payload = build_derived_entry(
            symbol="US.CPI.YOY",
            calc="yoy",
            params={"source": "macro:us_cpi_hl", "mode": "pct"},
            concept="CPI.YOY",
            country="US",
            frequency="M",
            unit="pct",
            canonical=True,
            tags={"vendor": "BLS"},
            description="CPI headline year-over-year",
        )
        assert payload["concept"] == "CPI.YOY"
        assert payload["country"] == "US"
        assert payload["frequency"] == "M"
        assert payload["unit"] == "pct"
        assert payload["canonical"] is True
        assert payload["tags"] == {"vendor": "BLS"}
        assert payload["description"] == "CPI headline year-over-year"

    def test_batch_enabled_passes_through(self) -> None:
        payload = build_derived_entry(
            symbol="US.CPI.YOY",
            calc="yoy",
            params={"source": "macro:us_cpi_hl", "mode": "pct"},
            batch_enabled=True,
            batch_history_depth=240,
            batch_schedule_cron="0 6 * * *",
        )
        assert payload["batch_enabled"] is True
        assert payload["batch_history_depth"] == 240
        assert payload["batch_schedule_cron"] == "0 6 * * *"


class TestParseParams:
    def test_valid_json_object(self) -> None:
        parsed = _parse_params('{"source": "x", "mode": "pct"}')
        assert parsed == {"source": "x", "mode": "pct"}

    def test_invalid_json_raises(self) -> None:
        with pytest.raises(SystemExit, match="invalid JSON"):
            _parse_params("not json")

    def test_non_object_raises(self) -> None:
        with pytest.raises(SystemExit, match="must be a JSON object"):
            _parse_params("[1, 2, 3]")
