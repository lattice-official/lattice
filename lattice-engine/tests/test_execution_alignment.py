"""Tests for date alignment logic."""

from __future__ import annotations

import pandas as pd
import pytest

from lattice_engine.execution.alignment import apply_alignment


def _make_series(dates: list[str], values: list[float]) -> pd.Series:
    idx = pd.DatetimeIndex(dates)
    return pd.Series(values, index=idx, dtype=float)


class TestAlignNone:
    def test_pass_through(self) -> None:
        s = _make_series(["2025-01-01", "2025-01-02"], [1.0, 2.0])
        result = apply_alignment({"a": s}, {"a": None})
        pd.testing.assert_series_equal(result["a"], s)

    def test_empty_inputs(self) -> None:
        result = apply_alignment({}, {})
        assert result == {}


class TestAlignInner:
    def test_two_deps_common_dates(self) -> None:
        a = _make_series(
            ["2025-01-01", "2025-01-02", "2025-01-03"], [1.0, 2.0, 3.0]
        )
        b = _make_series(
            ["2025-01-02", "2025-01-03", "2025-01-06"], [10.0, 20.0, 30.0]
        )
        result = apply_alignment(
            {"a": a, "b": b}, {"a": "inner", "b": "inner"}
        )

        # Common dates: Jan 2, Jan 3
        assert len(result["a"]) == 2
        assert len(result["b"]) == 2
        assert list(result["a"].values) == [2.0, 3.0]
        assert list(result["b"].values) == [10.0, 20.0]

    def test_no_overlap_produces_empty(self) -> None:
        a = _make_series(["2025-01-01"], [1.0])
        b = _make_series(["2025-06-01"], [2.0])
        result = apply_alignment(
            {"a": a, "b": b}, {"a": "inner", "b": "inner"}
        )
        assert result["a"].empty
        assert result["b"].empty

    def test_single_dep_is_noop(self) -> None:
        s = _make_series(["2025-01-01", "2025-01-02"], [1.0, 2.0])
        result = apply_alignment({"a": s}, {"a": "inner"})
        pd.testing.assert_series_equal(result["a"], s)


class TestAlignFfill:
    def test_two_deps_union_with_ffill(self) -> None:
        a = _make_series(["2025-01-01", "2025-01-03"], [1.0, 3.0])
        b = _make_series(["2025-01-01", "2025-01-02"], [10.0, 20.0])
        result = apply_alignment(
            {"a": a, "b": b}, {"a": "ffill", "b": "ffill"}
        )

        # Union: Jan 1, 2, 3
        assert len(result["a"]) == 3
        assert len(result["b"]) == 3
        # a: 1.0 on Jan 1, ffill 1.0 on Jan 2, 3.0 on Jan 3
        assert list(result["a"].values) == [1.0, 1.0, 3.0]
        # b: 10.0 on Jan 1, 20.0 on Jan 2, ffill 20.0 on Jan 3
        assert list(result["b"].values) == [10.0, 20.0, 20.0]

    def test_single_dep_is_noop(self) -> None:
        s = _make_series(["2025-01-01", "2025-01-03"], [1.0, 3.0])
        result = apply_alignment({"a": s}, {"a": "ffill"})
        pd.testing.assert_series_equal(result["a"], s)


class TestMixedModes:
    def test_inner_and_none(self) -> None:
        a = _make_series(["2025-01-01", "2025-01-02"], [1.0, 2.0])
        b = _make_series(["2025-01-02", "2025-01-03"], [10.0, 20.0])
        c = _make_series(
            ["2025-01-01", "2025-01-02", "2025-01-03"], [100.0, 200.0, 300.0]
        )

        result = apply_alignment(
            {"a": a, "b": b, "c": c},
            {"a": "inner", "b": "inner", "c": None},
        )

        # a and b inner: common = Jan 2
        assert len(result["a"]) == 1
        assert len(result["b"]) == 1
        # c untouched
        assert len(result["c"]) == 3

    def test_inner_and_ffill_independent(self) -> None:
        a = _make_series(["2025-01-01", "2025-01-03"], [1.0, 3.0])
        b = _make_series(["2025-01-02"], [10.0])
        c = _make_series(["2025-01-01", "2025-01-02"], [100.0, 200.0])
        d = _make_series(["2025-01-03"], [300.0])

        result = apply_alignment(
            {"a": a, "b": b, "c": c, "d": d},
            {"a": "inner", "b": "inner", "c": "ffill", "d": "ffill"},
        )

        # inner group (a, b): no common dates -> empty
        assert result["a"].empty
        assert result["b"].empty

        # ffill group (c, d): union = Jan 1, 2, 3
        assert len(result["c"]) == 3
        assert len(result["d"]) == 3
