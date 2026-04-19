"""Tests for metadata dataclasses and extract_metadata."""

import pytest

from lattice_sdk.decorators import calculation
from lattice_sdk.descriptors import Dep, Param
from lattice_sdk.metadata import CalcMetadata, DepMetadata, ParamSchema, extract_metadata

# ---------------------------------------------------------------------------
# ParamSchema
# ---------------------------------------------------------------------------


class TestParamSchema:
    def test_to_dict(self) -> None:
        ps = ParamSchema(type="int", required=True)
        assert ps.to_dict() == {"type": "int", "required": True}

    def test_frozen(self) -> None:
        ps = ParamSchema(type="int", required=True)
        with pytest.raises(AttributeError):
            ps.type = "float"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# DepMetadata
# ---------------------------------------------------------------------------


class TestDepMetadata:
    def test_to_dict_string_source(self) -> None:
        dm = DepMetadata(source="market_data:rates", params={})
        assert dm.to_dict() == {"source": "market_data:rates", "params": {}}

    def test_to_dict_param_source(self) -> None:
        dm = DepMetadata(source=Param("src"), params={})
        assert dm.to_dict() == {"source": {"param": "src"}, "params": {}}

    def test_to_dict_mixed_params(self) -> None:
        dm = DepMetadata(
            source="calc_a",
            params={"window": 20, "curve": Param("curve")},
        )
        d = dm.to_dict()
        assert d["params"]["window"] == 20
        assert d["params"]["curve"] == {"param": "curve"}

    def test_align_default_none(self) -> None:
        dm = DepMetadata(source="src", params={})
        assert dm.align is None

    def test_to_dict_align_string(self) -> None:
        dm = DepMetadata(source="src", params={}, align="inner")
        d = dm.to_dict()
        assert d["align"] == "inner"

    def test_to_dict_align_param(self) -> None:
        dm = DepMetadata(source="src", params={}, align=Param("mode"))
        d = dm.to_dict()
        assert d["align"] == {"param": "mode"}

    def test_to_dict_align_none_omitted(self) -> None:
        dm = DepMetadata(source="src", params={})
        assert "align" not in dm.to_dict()

    def test_frozen(self) -> None:
        dm = DepMetadata(source="src", params={})
        with pytest.raises(AttributeError):
            dm.source = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# CalcMetadata
# ---------------------------------------------------------------------------


class TestCalcMetadata:
    def test_to_dict_full(self) -> None:
        from lattice_sdk.descriptors import Lookback

        cm = CalcMetadata(
            name="realized_vol",
            lookback=Lookback(20, "bd"),
            lookback_param=None,
            description="Realized volatility",
            dependencies={
                "rates": DepMetadata(source="market_data:rates", params={}),
            },
            parameters={},
        )
        d = cm.to_dict()
        assert d["name"] == "realized_vol"
        assert d["lookback"] == {"n": 20, "unit": "bd"}
        assert d["lookback_param"] is None
        assert d["description"] == "Realized volatility"
        assert d["dependencies"]["rates"] == {"source": "market_data:rates", "params": {}}
        assert d["parameters"] == {}
        assert d["frequency"] == "D"

    def test_frozen(self) -> None:
        cm = CalcMetadata(
            name="x",
            lookback=None,
            lookback_param=None,
            description="",
            dependencies={},
            parameters={},
        )
        with pytest.raises(AttributeError):
            cm.name = "y"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# extract_metadata
# ---------------------------------------------------------------------------


class TestExtractMetadata:
    def test_basic(self) -> None:
        from lattice_sdk.descriptors import Lookback

        @calculation(lookback=20)
        def realized_vol(rates: object = Dep("market_data:rates")) -> None: ...

        meta = extract_metadata(realized_vol)
        assert isinstance(meta, CalcMetadata)
        assert meta.name == "realized_vol"
        assert meta.lookback == Lookback(20, "bd")
        assert meta.lookback_param is None
        assert meta.frequency == "D"

    def test_undecorated_raises(self) -> None:
        def plain_func() -> None: ...

        with pytest.raises(ValueError, match="not decorated"):
            extract_metadata(plain_func)

    def test_dependencies_converted(self) -> None:
        @calculation
        def my_calc(data: object = Dep("src", window=Param("w"))) -> None: ...

        meta = extract_metadata(my_calc)
        assert "data" in meta.dependencies
        dep = meta.dependencies["data"]
        assert isinstance(dep, DepMetadata)
        assert dep.source == "src"
        assert dep.params["window"] == Param("w")

    def test_parameters_converted(self) -> None:
        @calculation
        def my_calc(window: int = Param("window")) -> None: ...

        meta = extract_metadata(my_calc)
        assert "window" in meta.parameters
        ps = meta.parameters["window"]
        assert isinstance(ps, ParamSchema)
        assert ps.type == "int"
        assert ps.required is True

    def test_full_rolling_mean_example(self) -> None:
        @calculation(lookback_param="window")
        def rolling_mean(
            data: object = Dep(source=Param("source")),
            window: int = Param("window"),
        ) -> None: ...

        meta = extract_metadata(rolling_mean)
        assert meta.name == "rolling_mean"
        assert meta.lookback is None
        assert meta.lookback_param == "window"

        # Dependencies
        assert "data" in meta.dependencies
        assert meta.dependencies["data"].source == Param("source")

        # Parameters
        assert meta.parameters["source"].type == "string"
        assert meta.parameters["window"].type == "int"

    def test_to_dict_matches_manifest_schema(self) -> None:
        @calculation(lookback=20, description="Vol calc")
        def realized_vol(rates: object = Dep("market_data:rates")) -> None: ...

        d = extract_metadata(realized_vol).to_dict()
        assert d == {
            "name": "realized_vol",
            "lookback": {"n": 20, "unit": "bd"},
            "lookback_param": None,
            "description": "Vol calc",
            "dependencies": {
                "rates": {"source": "market_data:rates", "params": {}},
            },
            "parameters": {},
            "frequency": "D",
        }

    def test_to_dict_param_serialization(self) -> None:
        @calculation
        def my_calc(data: object = Dep(source=Param("source"), window=Param("w"))) -> None: ...

        d = extract_metadata(my_calc).to_dict()
        dep = d["dependencies"]["data"]
        assert dep["source"] == {"param": "source"}
        assert dep["params"]["window"] == {"param": "w"}

    def test_align_extracted(self) -> None:
        @calculation
        def spread(
            a: object = Dep("market_data:a", align="inner"),
            b: object = Dep("market_data:b", align="asof"),
        ) -> None: ...

        meta = extract_metadata(spread)
        assert meta.dependencies["a"].align == "inner"
        assert meta.dependencies["b"].align == "asof"

    def test_align_param_extracted(self) -> None:
        @calculation
        def diff(
            a: object = Dep(Param("source_a"), align=Param("align_mode")),
        ) -> None: ...

        meta = extract_metadata(diff)
        assert meta.dependencies["a"].align == Param("align_mode")

    def test_align_none_when_not_specified(self) -> None:
        @calculation
        def my_calc(data: object = Dep("src")) -> None: ...

        meta = extract_metadata(my_calc)
        assert meta.dependencies["data"].align is None

    def test_to_dict_align_serialization(self) -> None:
        @calculation
        def spread(
            a: object = Dep("src_a", align="inner"),
            b: object = Dep("src_b", align=Param("mode")),
        ) -> None: ...

        d = extract_metadata(spread).to_dict()
        assert d["dependencies"]["a"]["align"] == "inner"
        assert d["dependencies"]["b"]["align"] == {"param": "mode"}
