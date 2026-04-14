"""Tests for deterministic parameter hashing."""

from __future__ import annotations

from lattice_engine.dag.hashing import compute_params_hash


class TestComputeParamsHash:
    def test_empty_dict(self) -> None:
        h = compute_params_hash({})
        assert isinstance(h, str)
        assert len(h) == 16

    def test_deterministic(self) -> None:
        params = {"window": 20, "source": "market_data:swap_10y"}
        assert compute_params_hash(params) == compute_params_hash(params)

    def test_key_order_independent(self) -> None:
        a = {"a": 1, "b": 2, "c": 3}
        b = {"c": 3, "a": 1, "b": 2}
        assert compute_params_hash(a) == compute_params_hash(b)

    def test_different_values_differ(self) -> None:
        a = {"window": 20}
        b = {"window": 60}
        assert compute_params_hash(a) != compute_params_hash(b)

    def test_nested_dict(self) -> None:
        params = {
            "source": {
                "calc": "rolling_std",
                "params": {"source": "market_data:swap_10y", "window": 20},
            },
            "window": 60,
        }
        h = compute_params_hash(params)
        assert len(h) == 16

    def test_nested_dict_key_order_independent(self) -> None:
        a = {
            "source": {
                "calc": "rolling_std",
                "params": {"window": 20, "source": "market_data:swap_10y"},
            },
            "window": 60,
        }
        b = {
            "window": 60,
            "source": {
                "params": {"source": "market_data:swap_10y", "window": 20},
                "calc": "rolling_std",
            },
        }
        assert compute_params_hash(a) == compute_params_hash(b)

    def test_string_vs_int_differ(self) -> None:
        a = {"window": 20}
        b = {"window": "20"}
        assert compute_params_hash(a) != compute_params_hash(b)

    def test_list_values(self) -> None:
        params = {"items": [1, 2, 3]}
        h = compute_params_hash(params)
        assert len(h) == 16

    def test_bool_values(self) -> None:
        a = {"flag": True}
        b = {"flag": False}
        assert compute_params_hash(a) != compute_params_hash(b)

    def test_none_value(self) -> None:
        params = {"x": None}
        h = compute_params_hash(params)
        assert len(h) == 16
