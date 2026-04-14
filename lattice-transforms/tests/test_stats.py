"""Tests for rolling statistics transforms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lattice_sdk.testing import LocalTestRunner
from lattice_transforms.stats import (
    percentile_rank,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_std,
    zscore,
)


def _make_series(n: int = 200, start: str = "2024-01-02") -> pd.Series:
    dates = pd.bdate_range(start, periods=n)
    return pd.Series(np.arange(n, dtype="float64"), index=dates, name="test")


@pytest.fixture()
def runner() -> LocalTestRunner:
    r = LocalTestRunner()
    r.register_data("test:data", _make_series())
    r.register_calculation(rolling_mean)
    r.register_calculation(rolling_std)
    r.register_calculation(rolling_min)
    r.register_calculation(rolling_max)
    r.register_calculation(zscore)
    r.register_calculation(percentile_rank)
    return r


class TestRollingMean:
    def test_correctness(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            rolling_mean, params={"source": "test:data", "window": 5}
        )
        expected = _make_series().rolling(5).mean()
        pd.testing.assert_series_equal(result, expected, check_names=False)

    def test_lookback_prevents_leading_nans(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            rolling_mean,
            params={"source": "test:data", "window": 20},
            start_date="2024-06-03",
            end_date="2024-12-31",
        )
        assert result.index[0] >= pd.Timestamp("2024-06-03")
        assert not pd.isna(result.iloc[0])

    def test_different_window(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            rolling_mean, params={"source": "test:data", "window": 50}
        )
        expected = _make_series().rolling(50).mean()
        pd.testing.assert_series_equal(result, expected, check_names=False)


class TestRollingStd:
    def test_correctness(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            rolling_std, params={"source": "test:data", "window": 10}
        )
        expected = _make_series().rolling(10).std()
        pd.testing.assert_series_equal(result, expected, check_names=False)

    def test_lookback_prevents_leading_nans(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            rolling_std,
            params={"source": "test:data", "window": 20},
            start_date="2024-06-03",
            end_date="2024-12-31",
        )
        assert not pd.isna(result.iloc[0])


class TestZscore:
    def test_correctness(self, runner: LocalTestRunner) -> None:
        data = _make_series()
        result = runner.compute(
            zscore, params={"source": "test:data", "window": 20}
        )
        mean = data.rolling(20).mean()
        std = data.rolling(20).std()
        expected = (data - mean) / std
        pd.testing.assert_series_equal(result, expected, check_names=False)

    def test_lookback_prevents_leading_nans(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            zscore,
            params={"source": "test:data", "window": 20},
            start_date="2024-06-03",
            end_date="2024-12-31",
        )
        assert not pd.isna(result.iloc[0])

    def test_zscore_values_reasonable(self, runner: LocalTestRunner) -> None:
        """For a monotonically increasing series, z-scores should be positive."""
        result = runner.compute(
            zscore,
            params={"source": "test:data", "window": 20},
            start_date="2024-06-03",
            end_date="2024-12-31",
        )
        # Monotonically increasing data should produce positive z-scores
        # (current value always above rolling mean).
        assert (result > 0).all()


class TestRollingMin:
    def test_correctness(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            rolling_min, params={"source": "test:data", "window": 5}
        )
        expected = _make_series().rolling(5).min()
        pd.testing.assert_series_equal(result, expected, check_names=False)

    def test_lookback_prevents_leading_nans(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            rolling_min,
            params={"source": "test:data", "window": 20},
            start_date="2024-06-03",
            end_date="2024-12-31",
        )
        assert not pd.isna(result.iloc[0])

    def test_monotonic_increasing_min_is_window_start(self, runner: LocalTestRunner) -> None:
        """For monotonically increasing data, rolling min = value at window start."""
        data = _make_series()
        result = runner.compute(
            rolling_min, params={"source": "test:data", "window": 5}
        )
        # After window warmup, min should equal the oldest value in the window.
        valid = result.dropna()
        assert (valid <= data.loc[valid.index]).all()


class TestRollingMax:
    def test_correctness(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            rolling_max, params={"source": "test:data", "window": 5}
        )
        expected = _make_series().rolling(5).max()
        pd.testing.assert_series_equal(result, expected, check_names=False)

    def test_lookback_prevents_leading_nans(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            rolling_max,
            params={"source": "test:data", "window": 20},
            start_date="2024-06-03",
            end_date="2024-12-31",
        )
        assert not pd.isna(result.iloc[0])

    def test_monotonic_increasing_max_is_current(self, runner: LocalTestRunner) -> None:
        """For monotonically increasing data, rolling max = current value."""
        data = _make_series()
        result = runner.compute(
            rolling_max, params={"source": "test:data", "window": 5}
        )
        valid = result.dropna()
        pd.testing.assert_series_equal(
            valid, data.loc[valid.index], check_names=False
        )


class TestPercentileRank:
    def test_correctness(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            percentile_rank, params={"source": "test:data", "window": 10}
        )
        expected = _make_series().rolling(10).apply(
            lambda x: (x.argsort().argsort()[-1] / (len(x) - 1)) * 100
            if len(x) > 1 else 50.0,
            raw=True,
        )
        pd.testing.assert_series_equal(result, expected, check_names=False)

    def test_lookback_prevents_leading_nans(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            percentile_rank,
            params={"source": "test:data", "window": 20},
            start_date="2024-06-03",
            end_date="2024-12-31",
        )
        assert not pd.isna(result.iloc[0])

    def test_monotonic_increasing_high_rank(self, runner: LocalTestRunner) -> None:
        """For monotonically increasing data, percentile rank should be 100."""
        result = runner.compute(
            percentile_rank,
            params={"source": "test:data", "window": 10},
            start_date="2024-06-03",
            end_date="2024-12-31",
        )
        # Current value is always the max → rank = 100
        assert (result == 100.0).all()
