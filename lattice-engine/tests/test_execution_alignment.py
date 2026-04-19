"""Tests for date alignment logic (Step 18 modes)."""

from __future__ import annotations

import pandas as pd
import pytest

from lattice_engine.execution.alignment import (
    AlignmentRequiredError,
    apply_alignment,
)


def _make_series(dates: list[str], values: list[float]) -> pd.Series:
    idx = pd.DatetimeIndex(dates)
    return pd.Series(values, index=idx, dtype=float)


class TestAlignNone:
    def test_pass_through_when_all_none(self) -> None:
        s = _make_series(["2025-01-01", "2025-01-02"], [1.0, 2.0])
        result = apply_alignment({"a": s}, {"a": None})
        pd.testing.assert_series_equal(result["a"], s)

    def test_empty_inputs(self) -> None:
        result = apply_alignment({}, {})
        assert result == {}

    def test_none_collapses_to_inner_when_sibling_declared(self) -> None:
        """When some inputs declare alignment, None siblings join the inner group."""
        a = _make_series(["2025-01-01", "2025-01-02"], [1.0, 2.0])
        b = _make_series(["2025-01-02", "2025-01-03"], [10.0, 20.0])

        result = apply_alignment(
            {"a": a, "b": b}, {"a": "inner", "b": None}
        )
        # Intersection: Jan 2 only.
        assert len(result["a"]) == 1
        assert len(result["b"]) == 1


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


class TestAlignAsof:
    def test_backward_fill_onto_consumer_index(self) -> None:
        # Daily consumer, monthly producer. Consumer (inner) pins the index.
        daily = _make_series(
            ["2025-01-10", "2025-01-15", "2025-02-05"], [1.0, 2.0, 3.0]
        )
        monthly = _make_series(
            ["2024-12-31", "2025-01-31"], [100.0, 200.0]
        )
        result = apply_alignment(
            {"d": daily, "m": monthly}, {"d": "inner", "m": "asof"}
        )
        # For each daily date, carry the last monthly value on or before it.
        assert list(result["m"].values) == [100.0, 100.0, 200.0]

    def test_asof_without_inner_raises(self) -> None:
        a = _make_series(["2025-01-01"], [1.0])
        with pytest.raises(AlignmentRequiredError):
            apply_alignment({"a": a}, {"a": "asof"})


class TestAlignUpsampleFfill:
    def test_upsample_via_ffill(self) -> None:
        weekly = _make_series(
            ["2025-01-03", "2025-01-10", "2025-01-17"], [1.0, 2.0, 3.0]
        )
        # Daily consumer that defines the target.
        daily = _make_series(
            ["2025-01-06", "2025-01-13"], [100.0, 200.0]
        )
        result = apply_alignment(
            {"d": daily, "w": weekly}, {"d": "inner", "w": "upsample:ffill"}
        )
        # Jan 6 takes last weekly ≤ Jan 6 → Jan 3 (1.0).
        # Jan 13 takes last weekly ≤ Jan 13 → Jan 10 (2.0).
        assert list(result["w"].values) == [1.0, 2.0]


class TestAlignDownsampleLast:
    def test_take_last_per_bucket(self) -> None:
        # Daily producer, quarterly consumer.
        daily = _make_series(
            [
                "2025-01-31", "2025-02-28", "2025-03-31",
                "2025-04-30", "2025-05-30", "2025-06-30",
            ],
            [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        )
        quarterly = _make_series(
            ["2025-03-31", "2025-06-30"], [0.0, 0.0]
        )
        result = apply_alignment(
            {"q": quarterly, "d": daily},
            {"q": "inner", "d": "downsample:last"},
        )
        # Bucket 0 (≤ Mar 31): last daily is Mar 31 value 30.0.
        # Bucket 1 (> Mar 31, ≤ Jun 30): last daily is Jun 30 value 60.0.
        assert list(result["d"].values) == [30.0, 60.0]


class TestInvalidModes:
    def test_legacy_ffill_rejected(self) -> None:
        # Bare ``ffill`` was replaced by ``upsample:ffill`` / ``asof``.
        a = _make_series(["2025-01-01", "2025-01-02"], [1.0, 2.0])
        b = _make_series(["2025-01-01"], [10.0])
        with pytest.raises(ValueError):
            apply_alignment(
                {"a": a, "b": b},
                {"a": "inner", "b": "ffill"},
            )
