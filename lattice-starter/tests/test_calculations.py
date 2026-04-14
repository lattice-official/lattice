"""Tests for starter calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lattice_sdk.testing import LocalTestRunner
from lattice_starter.calculations import rolling_change, scaled


def _make_series(n: int = 100, start: str = "2024-01-02") -> pd.Series:
    dates = pd.bdate_range(start, periods=n)
    return pd.Series(np.arange(n, dtype="float64"), index=dates, name="test")


@pytest.fixture()
def runner() -> LocalTestRunner:
    r = LocalTestRunner()
    r.register_data("test:data", _make_series())
    r.register_calculation(scaled)
    r.register_calculation(rolling_change)
    return r


class TestScaled:
    def test_correctness(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            scaled, params={"source": "test:data", "factor": 2.0}
        )
        expected = _make_series() * 2.0
        pd.testing.assert_series_equal(result, expected, check_names=False)

    def test_fractional_factor(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            scaled, params={"source": "test:data", "factor": 0.5}
        )
        expected = _make_series() * 0.5
        pd.testing.assert_series_equal(result, expected, check_names=False)

    def test_negative_factor(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            scaled, params={"source": "test:data", "factor": -1.0}
        )
        expected = _make_series() * -1.0
        pd.testing.assert_series_equal(result, expected, check_names=False)


class TestRollingChange:
    def test_correctness(self, runner: LocalTestRunner) -> None:
        data = _make_series()
        result = runner.compute(
            rolling_change, params={"source": "test:data", "window": 5}
        )
        expected = data - data.shift(5)
        pd.testing.assert_series_equal(result, expected, check_names=False)

    def test_lookback_prevents_leading_nans(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            rolling_change,
            params={"source": "test:data", "window": 10},
            start_date="2024-03-01",
            end_date="2024-06-30",
        )
        assert result.index[0] >= pd.Timestamp("2024-03-01")
        assert not pd.isna(result.iloc[0])

    def test_monotonic_series_constant_change(self, runner: LocalTestRunner) -> None:
        """For series [0, 1, 2, ...], rolling_change with window=1 should be 1.0."""
        result = runner.compute(
            rolling_change, params={"source": "test:data", "window": 1}
        )
        valid = result.dropna()
        assert (valid == 1.0).all()
