"""Tests for return calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lattice_sdk.testing import LocalTestRunner
from lattice_transforms.returns import cumulative_returns, log_returns, simple_returns


def _make_price_series(n: int = 100, start: str = "2024-01-02") -> pd.Series:
    """Create a price-like series (positive, non-zero)."""
    dates = pd.bdate_range(start, periods=n)
    # Start at 100, random walk-ish via cumulative sum of small changes.
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(n) * 0.5)
    return pd.Series(prices, index=dates, name="price")


@pytest.fixture()
def runner() -> LocalTestRunner:
    r = LocalTestRunner()
    r.register_data("test:price", _make_price_series())
    r.register_calculation(simple_returns)
    r.register_calculation(log_returns)
    r.register_calculation(cumulative_returns)
    return r


class TestSimpleReturns:
    def test_correctness(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            simple_returns, params={"source": "test:price"}
        )
        expected = _make_price_series().pct_change()
        pd.testing.assert_series_equal(result, expected, check_names=False)

    def test_lookback_provides_first_value(self, runner: LocalTestRunner) -> None:
        """With lookback=1, the first value in a date-ranged result should not be NaN."""
        result = runner.compute(
            simple_returns,
            params={"source": "test:price"},
            start_date="2024-03-01",
            end_date="2024-06-30",
        )
        assert result.index[0] >= pd.Timestamp("2024-03-01")
        assert not pd.isna(result.iloc[0])

    def test_values_are_percentage_changes(self, runner: LocalTestRunner) -> None:
        prices = _make_price_series()
        result = runner.compute(
            simple_returns, params={"source": "test:price"}
        )
        # Spot-check: second return = (p2 - p1) / p1
        expected_second = (prices.iloc[2] - prices.iloc[1]) / prices.iloc[1]
        assert abs(result.iloc[2] - expected_second) < 1e-10


class TestLogReturns:
    def test_correctness(self, runner: LocalTestRunner) -> None:
        prices = _make_price_series()
        result = runner.compute(
            log_returns, params={"source": "test:price"}
        )
        expected = np.log(prices / prices.shift(1))
        pd.testing.assert_series_equal(result, expected, check_names=False)

    def test_lookback_provides_first_value(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            log_returns,
            params={"source": "test:price"},
            start_date="2024-03-01",
            end_date="2024-06-30",
        )
        assert not pd.isna(result.iloc[0])

    def test_log_returns_close_to_simple_for_small_changes(
        self, runner: LocalTestRunner
    ) -> None:
        """For small returns, log returns ≈ simple returns."""
        simple = runner.compute(
            simple_returns, params={"source": "test:price"}
        )
        log_ret = runner.compute(
            log_returns, params={"source": "test:price"}
        )
        # Drop NaN and compare — should be close for small moves.
        simple_clean = simple.dropna()
        log_clean = log_ret.dropna()
        diff = (simple_clean - log_clean).abs()
        assert diff.max() < 0.01  # within 1% absolute for small moves


class TestCumulativeReturns:
    def test_correctness(self, runner: LocalTestRunner) -> None:
        prices = _make_price_series()
        result = runner.compute(
            cumulative_returns, params={"source": "test:price"}
        )
        expected = (prices / prices.iloc[0]) - 1
        pd.testing.assert_series_equal(result, expected, check_names=False)

    def test_first_value_is_zero(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            cumulative_returns, params={"source": "test:price"}
        )
        assert result.iloc[0] == 0.0

    def test_increasing_prices_positive_returns(self, runner: LocalTestRunner) -> None:
        """Strictly increasing prices should produce positive cumulative returns."""
        increasing = pd.Series(
            np.arange(100, 200, dtype="float64"),
            index=pd.bdate_range("2024-01-02", periods=100),
            name="up",
        )
        r = LocalTestRunner()
        r.register_data("test:up", increasing)
        r.register_calculation(cumulative_returns)
        result = r.compute(cumulative_returns, params={"source": "test:up"})
        assert (result.iloc[1:] > 0).all()
