"""Tests for the @calculation decorator."""

import pytest

from lattice_sdk.decorators import calculation
from lattice_sdk.descriptors import Dep, Param

# ---------------------------------------------------------------------------
# Basic decoration
# ---------------------------------------------------------------------------


class TestBasicDecoration:
    def test_bare_decorator(self) -> None:
        @calculation
        def my_calc() -> None: ...

        assert hasattr(my_calc, "__lattice__")

    def test_decorator_with_empty_parens(self) -> None:
        @calculation()
        def my_calc() -> None: ...

        assert hasattr(my_calc, "__lattice__")

    def test_returns_original_function(self) -> None:
        def my_calc() -> None: ...

        decorated = calculation(my_calc)
        assert decorated is my_calc

    def test_function_still_callable(self) -> None:
        @calculation
        def add(a: int = 1, b: int = 2) -> int:
            return a + b

        assert add(3, 4) == 7


# ---------------------------------------------------------------------------
# Name
# ---------------------------------------------------------------------------


class TestName:
    def test_defaults_to_function_name(self) -> None:
        @calculation
        def my_calc() -> None: ...

        assert my_calc.__lattice__["name"] == "my_calc"

    def test_explicit_name(self) -> None:
        @calculation(name="custom_name")
        def my_calc() -> None: ...

        assert my_calc.__lattice__["name"] == "custom_name"


# ---------------------------------------------------------------------------
# Description
# ---------------------------------------------------------------------------


class TestDescription:
    def test_from_docstring(self) -> None:
        @calculation
        def my_calc() -> None:
            """Calculate something useful."""

        assert my_calc.__lattice__["description"] == "Calculate something useful."

    def test_explicit_overrides_docstring(self) -> None:
        @calculation(description="Explicit description")
        def my_calc() -> None:
            """This should be ignored."""

        assert my_calc.__lattice__["description"] == "Explicit description"

    def test_no_description_no_docstring(self) -> None:
        @calculation
        def my_calc() -> None: ...

        assert my_calc.__lattice__["description"] == ""


# ---------------------------------------------------------------------------
# Lookback
# ---------------------------------------------------------------------------


class TestLookback:
    def test_static_lookback_int_coerced_to_bd(self) -> None:
        from lattice_sdk.descriptors import Lookback

        @calculation(lookback=20)
        def my_calc() -> None: ...

        assert my_calc.__lattice__["lookback"] == Lookback(20, "bd")

    def test_static_lookback_explicit_lookback_object(self) -> None:
        from lattice_sdk.descriptors import Lookback

        @calculation(lookback=Lookback(12, "obs"))
        def my_calc() -> None: ...

        assert my_calc.__lattice__["lookback"] == Lookback(12, "obs")

    def test_lookback_zero_is_valid(self) -> None:
        from lattice_sdk.descriptors import Lookback

        @calculation(lookback=0)
        def my_calc() -> None: ...

        assert my_calc.__lattice__["lookback"] == Lookback(0, "bd")

    def test_lookback_none_by_default(self) -> None:
        @calculation
        def my_calc() -> None: ...

        assert my_calc.__lattice__["lookback"] is None

    def test_negative_lookback_raises(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):

            @calculation(lookback=-1)
            def my_calc() -> None: ...

    def test_lookback_param(self) -> None:
        @calculation(lookback_param="window")
        def my_calc() -> None: ...

        assert my_calc.__lattice__["lookback_param"] == "window"

    def test_mutual_exclusion(self) -> None:
        with pytest.raises(ValueError, match="mutually exclusive"):

            @calculation(lookback=20, lookback_param="window")
            def my_calc() -> None: ...


# ---------------------------------------------------------------------------
# Dependency extraction
# ---------------------------------------------------------------------------


class TestDependencyExtraction:
    def test_dep_extracted_from_default(self) -> None:
        @calculation
        def my_calc(rates: object = Dep("market_data:aapl_close")) -> None: ...

        deps = my_calc.__lattice__["dependencies"]
        assert "rates" in deps
        assert deps["rates"].source == "market_data:aapl_close"

    def test_multiple_deps(self) -> None:
        @calculation
        def my_calc(
            rates: object = Dep("market_data:rates"),
            fixings: object = Dep("market_data:fixings"),
        ) -> None: ...

        deps = my_calc.__lattice__["dependencies"]
        assert len(deps) == 2
        assert "rates" in deps
        assert "fixings" in deps

    def test_no_deps_valid(self) -> None:
        @calculation
        def my_calc() -> None: ...

        assert my_calc.__lattice__["dependencies"] == {}

    def test_non_dep_defaults_ignored(self) -> None:
        @calculation
        def my_calc(x: int = 10) -> None: ...

        assert my_calc.__lattice__["dependencies"] == {}
        assert my_calc.__lattice__["parameters"] == {}


# ---------------------------------------------------------------------------
# Parameter extraction
# ---------------------------------------------------------------------------


class TestParameterExtraction:
    def test_param_from_direct_default(self) -> None:
        @calculation
        def my_calc(window: int = Param("window")) -> None: ...

        params = my_calc.__lattice__["parameters"]
        assert "window" in params
        assert params["window"]["type"] == "int"
        assert params["window"]["required"] is True

    def test_param_from_dep_source(self) -> None:
        @calculation
        def my_calc(data: object = Dep(source=Param("source"))) -> None: ...

        params = my_calc.__lattice__["parameters"]
        assert "source" in params
        assert params["source"]["type"] == "string"

    def test_param_from_dep_kwargs(self) -> None:
        @calculation
        def my_calc(data: object = Dep("src", window=Param("w"))) -> None: ...

        params = my_calc.__lattice__["parameters"]
        assert "w" in params
        assert params["w"]["type"] == "string"

    def test_type_inference_float(self) -> None:
        @calculation
        def my_calc(threshold: float = Param("threshold")) -> None: ...

        assert my_calc.__lattice__["parameters"]["threshold"]["type"] == "float"

    def test_type_inference_bool(self) -> None:
        @calculation
        def my_calc(flag: bool = Param("flag")) -> None: ...

        assert my_calc.__lattice__["parameters"]["flag"]["type"] == "bool"

    def test_type_inference_str(self) -> None:
        @calculation
        def my_calc(label: str = Param("label")) -> None: ...

        assert my_calc.__lattice__["parameters"]["label"]["type"] == "string"

    def test_no_annotation_defaults_to_string(self) -> None:
        @calculation
        def my_calc(window=Param("window")) -> None: ...  # noqa: ANN001, B008

        assert my_calc.__lattice__["parameters"]["window"]["type"] == "string"

    def test_param_deduplication(self) -> None:
        """Same Param name in Dep kwarg and as direct default — one schema entry."""

        @calculation
        def my_calc(
            data: object = Dep("src", w=Param("window")),
            window: int = Param("window"),
        ) -> None: ...

        params = my_calc.__lattice__["parameters"]
        assert len(params) == 1
        assert "window" in params

    def test_direct_default_type_wins(self) -> None:
        """Direct annotation should override the 'string' default from Dep-internal discovery."""

        @calculation
        def my_calc(
            data: object = Dep("src", w=Param("window")),
            window: int = Param("window"),
        ) -> None: ...

        assert my_calc.__lattice__["parameters"]["window"]["type"] == "int"

    def test_lookback_param_auto_added(self) -> None:
        @calculation(lookback_param="window")
        def my_calc(data: object = Dep("src")) -> None: ...

        params = my_calc.__lattice__["parameters"]
        assert "window" in params
        assert params["window"]["type"] == "int"

    def test_all_params_required(self) -> None:
        @calculation
        def my_calc(
            data: object = Dep(source=Param("source")),
            window: int = Param("window"),
        ) -> None: ...

        for schema in my_calc.__lattice__["parameters"].values():
            assert schema["required"] is True


# ---------------------------------------------------------------------------
# Full example from design spec
# ---------------------------------------------------------------------------


class TestFullExample:
    def test_rolling_mean_example(self) -> None:
        @calculation(lookback_param="window")
        def rolling_mean(
            data: object = Dep(source=Param("source")),
            window: int = Param("window"),
        ) -> None: ...

        meta = rolling_mean.__lattice__
        assert meta["name"] == "rolling_mean"
        assert meta["lookback"] is None
        assert meta["lookback_param"] == "window"

        # Dependencies
        assert "data" in meta["dependencies"]
        dep = meta["dependencies"]["data"]
        assert dep.source == Param("source")

        # Parameters
        params = meta["parameters"]
        assert params["source"] == {"type": "string", "required": True}
        assert params["window"] == {"type": "int", "required": True}
