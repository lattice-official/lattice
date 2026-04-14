"""Tests for the local test runner (LocalTestRunner)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lattice_sdk.decorators import calculation
from lattice_sdk.descriptors import Dep, Param
from lattice_sdk.testing import LocalTestRunner

# ---------------------------------------------------------------------------
# Sample calculations
# ---------------------------------------------------------------------------


@calculation
def identity(data: object = Dep("market_data:test")) -> object:
    """Pass-through."""
    return data


@calculation(lookback=20)
def static_lookback_calc(data: object = Dep("market_data:test")) -> object:
    """Returns raw data — lookback only affects input expansion."""
    return data


@calculation(lookback_param="window")
def dynamic_rolling_mean(
    data: object = Dep(source=Param("source")),
    window: int = Param("window"),
) -> object:
    return data.rolling(window=window).mean()  # type: ignore[union-attr]


@calculation(lookback_param="win")
def alt_rolling_mean(
    data: object = Dep(source=Param("input_src")),
    win: int = Param("win"),
) -> object:
    """Same as dynamic_rolling_mean but with param names that don't collide with Dep.source."""
    return data.rolling(window=win).mean()  # type: ignore[union-attr]


@calculation
def double(data: object = Dep("identity")) -> object:
    """Depends on the identity calc."""
    return data * 2  # type: ignore[operator]


@calculation
def chain_end(data: object = Dep("double")) -> object:
    """End of a 3-calc chain: chain_end -> double -> identity -> data source."""
    return data + 1  # type: ignore[operator]


@calculation
def with_dep_params(
    data: object = Dep("alt_rolling_mean", input_src=Param("src"), win=Param("w")),
) -> object:
    """Forwards params to the upstream dep."""
    return data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_series(
    n: int = 100, start: str = "2024-01-02", name: str = "test"
) -> pd.Series:  # type: ignore[type-arg]
    dates = pd.bdate_range(start, periods=n)
    return pd.Series(np.arange(n, dtype="float64"), index=dates, name=name)


@pytest.fixture()
def runner() -> LocalTestRunner:
    """Pre-configured runner with a standard data source."""
    r = LocalTestRunner()
    r.register_data("market_data:test", _make_series())
    return r


# ---------------------------------------------------------------------------
# Basic compute
# ---------------------------------------------------------------------------


class TestLocalTestRunnerBasic:
    def test_register_data_and_compute(self, runner: LocalTestRunner) -> None:
        result = runner.compute(identity)
        expected = _make_series()
        pd.testing.assert_series_equal(result, expected, check_freq=False)

    def test_param_resolution_with_dynamic_source(
        self, runner: LocalTestRunner
    ) -> None:
        result = runner.compute(
            dynamic_rolling_mean,
            params={"source": "market_data:test", "window": 5},
        )
        expected = _make_series().rolling(window=5).mean()
        pd.testing.assert_series_equal(result, expected, check_freq=False)

    def test_missing_param_raises(self, runner: LocalTestRunner) -> None:
        # "window" is also the lookback_param, so omitting it fails at lookback resolution.
        with pytest.raises(ValueError, match="window"):
            runner.compute(dynamic_rolling_mean, params={"source": "market_data:test"})

    def test_missing_scalar_param_raises(self, runner: LocalTestRunner) -> None:
        # Provide window (lookback_param) but omit source (needed for Dep resolution).
        with pytest.raises(ValueError, match="Missing required parameter"):
            runner.compute(dynamic_rolling_mean, params={"window": 5})

    def test_unknown_source_raises(self, runner: LocalTestRunner) -> None:
        with pytest.raises(ValueError, match="Unknown source"):
            runner.compute(
                dynamic_rolling_mean,
                params={"source": "nonexistent:data", "window": 5},
            )

    def test_undecorated_function_raises(self, runner: LocalTestRunner) -> None:
        def plain_fn() -> None: ...

        with pytest.raises(ValueError, match="not decorated"):
            runner.compute(plain_fn)


# ---------------------------------------------------------------------------
# Dependency chains
# ---------------------------------------------------------------------------


class TestDependencyChain:
    def test_two_calc_chain(self, runner: LocalTestRunner) -> None:
        runner.register_calculation(identity)
        result = runner.compute(double)
        expected = _make_series() * 2
        pd.testing.assert_series_equal(result, expected, check_freq=False)

    def test_three_calc_chain(self, runner: LocalTestRunner) -> None:
        runner.register_calculation(identity)
        runner.register_calculation(double)
        result = runner.compute(chain_end)
        expected = _make_series() * 2 + 1
        pd.testing.assert_series_equal(result, expected, check_freq=False)

    def test_dep_params_forwarded(self, runner: LocalTestRunner) -> None:
        runner.register_calculation(alt_rolling_mean)
        result = runner.compute(
            with_dep_params,
            params={"src": "market_data:test", "w": 3},
        )
        expected = _make_series().rolling(window=3).mean()
        pd.testing.assert_series_equal(result, expected, check_freq=False)


# ---------------------------------------------------------------------------
# Lookback
# ---------------------------------------------------------------------------


class TestLookback:
    def test_static_lookback_expands_input(self) -> None:
        """With lookback=20, the function should receive data starting ~20 bdays
        before the requested start_date."""
        series = _make_series(n=200, start="2024-01-02")
        runner = LocalTestRunner()
        runner.register_data("market_data:test", series)

        # We'll use a wrapper that captures the input it receives.
        captured: dict[str, pd.Series] = {}  # type: ignore[type-arg]

        @calculation(lookback=20)
        def spy_calc(data: object = Dep("market_data:test")) -> object:
            captured["data"] = data  # type: ignore[assignment]
            return data

        start_date = "2024-06-03"  # a Monday
        runner.compute(spy_calc, start_date=start_date, end_date="2024-12-31")

        input_data = captured["data"]
        expected_expanded = pd.Timestamp(start_date) - pd.tseries.offsets.BDay(20)
        # The input should start at or before the expanded date.
        assert input_data.index[0] <= expected_expanded

    def test_dynamic_lookback_expands_input(self) -> None:
        series = _make_series(n=200, start="2024-01-02")
        runner = LocalTestRunner()
        runner.register_data("market_data:test", series)

        captured: dict[str, pd.Series] = {}  # type: ignore[type-arg]

        @calculation(lookback_param="window")
        def spy_dynamic(
            data: object = Dep(source=Param("source")),
            window: int = Param("window"),
        ) -> object:
            captured["data"] = data  # type: ignore[assignment]
            return data

        start_date = "2024-06-03"
        runner.compute(
            spy_dynamic,
            params={"source": "market_data:test", "window": 15},
            start_date=start_date,
            end_date="2024-12-31",
        )

        input_data = captured["data"]
        expected_expanded = pd.Timestamp(start_date) - pd.tseries.offsets.BDay(15)
        assert input_data.index[0] <= expected_expanded

    def test_output_trimmed_to_requested_range(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            static_lookback_calc,
            start_date="2024-03-01",
            end_date="2024-04-30",
        )
        assert result.index[0] >= pd.Timestamp("2024-03-01")
        assert result.index[-1] <= pd.Timestamp("2024-04-30")

    def test_insufficient_history_silently_passes(self) -> None:
        """Data starts 2024-03-01. Requesting start=2024-03-01 with lookback=20
        means expanded start is ~Feb 1. No error should be raised — the function
        receives whatever data is available."""
        short_series = _make_series(n=50, start="2024-03-01")
        runner = LocalTestRunner()
        runner.register_data("market_data:test", short_series)

        # Should not raise.
        result = runner.compute(
            static_lookback_calc,
            start_date="2024-03-01",
            end_date="2024-05-31",
        )
        assert len(result) > 0


# ---------------------------------------------------------------------------
# Date range
# ---------------------------------------------------------------------------


class TestDateRange:
    def test_no_date_range(self, runner: LocalTestRunner) -> None:
        result = runner.compute(identity)
        expected = _make_series()
        pd.testing.assert_series_equal(result, expected, check_freq=False)

    def test_start_date_only(self, runner: LocalTestRunner) -> None:
        result = runner.compute(identity, start_date="2024-03-01")
        assert result.index[0] >= pd.Timestamp("2024-03-01")

    def test_end_date_only(self, runner: LocalTestRunner) -> None:
        result = runner.compute(identity, end_date="2024-03-01")
        assert result.index[-1] <= pd.Timestamp("2024-03-01")

    def test_string_dates_work(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            identity, start_date="2024-03-01", end_date="2024-04-30"
        )
        assert result.index[0] >= pd.Timestamp("2024-03-01")
        assert result.index[-1] <= pd.Timestamp("2024-04-30")


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


class TestRegisterCalculation:
    def test_register_and_discover(self) -> None:
        runner = LocalTestRunner()
        runner.register_calculation(identity)
        assert "identity" in runner._calculations

    def test_register_undecorated_raises(self) -> None:
        runner = LocalTestRunner()

        def plain() -> None: ...

        with pytest.raises(ValueError, match="not decorated"):
            runner.register_calculation(plain)
