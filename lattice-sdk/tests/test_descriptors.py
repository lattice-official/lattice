"""Tests for Param and Dep descriptor classes."""

import pytest

from lattice_sdk.descriptors import Dep, Param

# ---------------------------------------------------------------------------
# Param
# ---------------------------------------------------------------------------


class TestParam:
    def test_stores_name(self) -> None:
        assert Param("window").name == "window"

    def test_repr(self) -> None:
        assert repr(Param("window")) == "Param('window')"

    def test_equality_same_name(self) -> None:
        assert Param("x") == Param("x")

    def test_inequality_different_name(self) -> None:
        assert Param("x") != Param("y")

    def test_not_equal_to_non_param(self) -> None:
        assert Param("x") != "x"
        assert Param("x") != 42

    def test_hashable_in_set(self) -> None:
        s = {Param("x"), Param("x"), Param("y")}
        assert len(s) == 2

    def test_usable_as_dict_key(self) -> None:
        d = {Param("x"): 1}
        assert d[Param("x")] == 1

    def test_empty_name(self) -> None:
        p = Param("")
        assert p.name == ""
        assert repr(p) == "Param('')"


# ---------------------------------------------------------------------------
# Dep
# ---------------------------------------------------------------------------


class TestDep:
    def test_stores_string_source(self) -> None:
        d = Dep("market_data:aapl_close")
        assert d.source == "market_data:aapl_close"

    def test_stores_param_source(self) -> None:
        d = Dep(Param("src"))
        assert d.source == Param("src")

    def test_stores_params(self) -> None:
        d = Dep("src", window=20, offset=5)
        assert d.params == {"window": 20, "offset": 5}

    def test_mixed_literal_and_param_kwargs(self) -> None:
        d = Dep("src", window=Param("w"), offset=5)
        assert d.params["window"] == Param("w")
        assert d.params["offset"] == 5

    def test_no_params(self) -> None:
        d = Dep("src")
        assert d.params == {}

    def test_repr_string_source(self) -> None:
        r = repr(Dep("src", window=20))
        assert r == "Dep('src', window=20)"

    def test_repr_param_source(self) -> None:
        r = repr(Dep(Param("s")))
        assert "Param('s')" in r

    def test_equality_same(self) -> None:
        a = Dep("src", window=20)
        b = Dep("src", window=20)
        assert a == b

    def test_inequality_different_source(self) -> None:
        assert Dep("a") != Dep("b")

    def test_inequality_different_params(self) -> None:
        assert Dep("src", window=20) != Dep("src", window=30)

    def test_not_equal_to_non_dep(self) -> None:
        assert Dep("src") != "src"

    def test_invalid_source_type_raises(self) -> None:
        with pytest.raises(TypeError, match="str or Param"):
            Dep(123)  # type: ignore[arg-type]

    def test_not_hashable(self) -> None:
        with pytest.raises(TypeError):
            hash(Dep("src"))

    # --- align ---

    def test_align_default_none(self) -> None:
        assert Dep("src").align is None

    def test_align_inner(self) -> None:
        d = Dep("src", align="inner")
        assert d.align == "inner"

    def test_align_asof(self) -> None:
        d = Dep("src", align="asof")
        assert d.align == "asof"

    def test_align_upsample_ffill(self) -> None:
        d = Dep("src", align="upsample:ffill")
        assert d.align == "upsample:ffill"

    def test_align_downsample_last(self) -> None:
        d = Dep("src", align="downsample:last")
        assert d.align == "downsample:last"

    def test_align_bare_ffill_rejected(self) -> None:
        with pytest.raises(ValueError, match="align"):
            Dep("src", align="ffill")

    def test_align_param(self) -> None:
        d = Dep("src", align=Param("align_mode"))
        assert d.align == Param("align_mode")

    def test_align_invalid_string_raises(self) -> None:
        with pytest.raises(ValueError, match="align"):
            Dep("src", align="outer")

    def test_align_invalid_type_raises(self) -> None:
        with pytest.raises(TypeError, match="align"):
            Dep("src", align=42)  # type: ignore[arg-type]

    def test_align_in_repr(self) -> None:
        r = repr(Dep("src", align="inner", window=20))
        assert "align='inner'" in r

    def test_align_not_in_repr_when_none(self) -> None:
        r = repr(Dep("src", window=20))
        assert "align" not in r

    def test_equality_includes_align(self) -> None:
        assert Dep("src", align="inner") == Dep("src", align="inner")
        assert Dep("src", align="inner") != Dep("src", align="asof")
        assert Dep("src", align="inner") != Dep("src")

    def test_align_with_params(self) -> None:
        d = Dep(Param("source"), align="asof", window=Param("w"))
        assert d.source == Param("source")
        assert d.align == "asof"
        assert d.params == {"window": Param("w")}


# ---------------------------------------------------------------------------
# Dep(as_of=...) — Step 16
# ---------------------------------------------------------------------------


class TestDepAsOf:
    def test_default_is_none(self) -> None:
        assert Dep("src").as_of is None

    def test_latest_string(self) -> None:
        assert Dep("src", as_of="latest").as_of == "latest"

    def test_specific_date(self) -> None:
        import datetime as dt
        d = Dep("src", as_of=dt.date(2024, 12, 31))
        assert d.as_of == dt.date(2024, 12, 31)

    def test_invalid_string_raises(self) -> None:
        import pytest as _pytest
        with _pytest.raises(ValueError, match="latest"):
            Dep("src", as_of="yesterday")

    def test_invalid_type_raises(self) -> None:
        import pytest as _pytest
        with _pytest.raises(TypeError, match="as_of"):
            Dep("src", as_of=42)  # type: ignore[arg-type]

    def test_repr_includes_as_of(self) -> None:
        r = repr(Dep("src", as_of="latest"))
        assert "as_of='latest'" in r

    def test_equality_includes_as_of(self) -> None:
        import datetime as dt
        assert Dep("src", as_of="latest") == Dep("src", as_of="latest")
        assert Dep("src", as_of="latest") != Dep("src")
        assert Dep("src", as_of=dt.date(2024, 1, 1)) != Dep(
            "src", as_of=dt.date(2024, 1, 2),
        )
