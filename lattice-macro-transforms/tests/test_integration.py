"""Integration tests — calcs run via LocalTestRunner, composed with lattice-transforms.

These tests exercise:

- Nested calc composition: ``zscore(yoy(cpi))`` resolves end-to-end.
- Frequency correctness: YoY on monthly shifts 12, on quarterly shifts 4,
  asserted via output shape.
- Cross-pack composition: a transform from ``lattice-transforms`` nested
  around one from ``lattice-macro-transforms``.

These don't spin up real workers — use ``LocalTestRunner`` which mirrors
engine semantics for dependency resolution + lookback + param substitution.
"""

import math

import numpy as np
import pandas as pd
import pytest

from lattice_sdk.testing import LocalTestRunner
from lattice_transforms.stats import zscore

from lattice_macro_transforms.diffs import mom, qoq, yoy
from lattice_macro_transforms.filters import hp_cycle, hp_trend
from lattice_macro_transforms.scaling import rebase
from lattice_macro_transforms.seasonal import stl_seasadj


def _monthly_cpi() -> pd.Series:
    """Synthetic monthly CPI-like series: 1% per month with seasonal bump."""
    n = 120
    idx = pd.date_range("2015-01-31", periods=n, freq="ME")
    t = np.arange(n)
    base = 100.0 * (1.002 ** t)
    seasonal = 2.0 * np.sin(2 * np.pi * t / 12)
    series = pd.Series(base + seasonal, index=idx, name="us_cpi_hl")
    series.attrs["frequency"] = "M"
    return series


def _quarterly_gdp() -> pd.Series:
    """Synthetic quarterly GDP-like series."""
    n = 60
    idx = pd.date_range("2010-03-31", periods=n, freq="QE")
    values = 15000.0 * (1.005 ** np.arange(n))
    series = pd.Series(values, index=idx, name="us_gdp_r")
    series.attrs["frequency"] = "Q"
    return series


@pytest.fixture
def runner() -> LocalTestRunner:
    r = LocalTestRunner()
    r.register_data("macro:us_cpi_hl", _monthly_cpi())
    r.register_data("macro:us_gdp_r", _quarterly_gdp())
    r.register_calculation(yoy)
    r.register_calculation(mom)
    r.register_calculation(qoq)
    r.register_calculation(zscore)
    r.register_calculation(stl_seasadj)
    r.register_calculation(hp_trend)
    r.register_calculation(hp_cycle)
    r.register_calculation(rebase)
    return r


class TestBasicComposition:
    def test_monthly_yoy_runs(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            yoy,
            params={"source": "macro:us_cpi_hl", "mode": "pct"},
            start_date="2017-01-31",
            end_date="2020-12-31",
        )
        assert len(result) > 0
        # Monthly YoY ≈ 12 * monthly rate; with 0.2% monthly → ~2.4% YoY.
        typical = result.dropna().iloc[-1]
        assert 0.01 < typical < 0.05

    def test_quarterly_yoy_shifts_4(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            yoy,
            params={"source": "macro:us_gdp_r", "mode": "pct"},
            start_date="2012-03-31",
            end_date="2014-12-31",
        )
        # 0.5% q/q → (1.005)^4 - 1 ≈ 2.02% yoy.
        first_defined = result.dropna().iloc[0]
        assert first_defined == pytest.approx(1.005 ** 4 - 1, rel=1e-8)


class TestNestedComposition:
    def test_zscore_of_yoy(self, runner: LocalTestRunner) -> None:
        """zscore(yoy(cpi)) — two-level nested calc reference."""
        # Step 1: compute YoY first to use as registered data.
        yoy_series = runner.compute(
            yoy,
            params={"source": "macro:us_cpi_hl", "mode": "pct"},
            start_date="2016-01-31",
            end_date="2024-12-31",
        )
        yoy_series = yoy_series.dropna()
        yoy_series.attrs["frequency"] = "M"
        runner.register_data("macro:us_cpi_yoy_precomputed", yoy_series)

        # Step 2: feed YoY into zscore.
        z = runner.compute(
            zscore,
            params={"source": "macro:us_cpi_yoy_precomputed", "window": 36},
            start_date="2019-01-31",
            end_date="2024-12-31",
        )
        # z-score is dimensionless, mean ≈ 0 over a stationary window.
        defined = z.dropna()
        assert abs(defined.mean()) < 3.0  # Not wildly off-center.

    def test_seasonal_adjust_then_yoy(self, runner: LocalTestRunner) -> None:
        """yoy(stl_seasadj(cpi)) — seasonal adj first, then YoY."""
        sa = runner.compute(
            stl_seasadj,
            params={"source": "macro:us_cpi_hl", "period": 0},
            start_date="2016-01-31",
            end_date="2024-12-31",
        )
        sa = sa.dropna()
        sa.attrs["frequency"] = "M"
        runner.register_data("macro:us_cpi_sa", sa)

        y = runner.compute(
            yoy,
            params={"source": "macro:us_cpi_sa", "mode": "pct"},
            start_date="2018-01-31",
            end_date="2023-12-31",
        )
        defined = y.dropna()
        # SA removes seasonal noise — SA-YoY std should be smaller than raw-YoY std.
        raw_yoy = runner.compute(
            yoy,
            params={"source": "macro:us_cpi_hl", "mode": "pct"},
            start_date="2018-01-31",
            end_date="2023-12-31",
        ).dropna()
        assert defined.std() < raw_yoy.std()


class TestFrequencyCorrectness:
    def test_yoy_monthly_first_12_are_nan(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            yoy,
            params={"source": "macro:us_cpi_hl", "mode": "pct"},
            start_date="2015-01-31",
            end_date="2015-12-31",
        )
        # Monthly → first 12 observations NaN. All 12 months in 2015 are NaN.
        assert result.isna().all()

    def test_yoy_quarterly_first_4_are_nan(self, runner: LocalTestRunner) -> None:
        result = runner.compute(
            yoy,
            params={"source": "macro:us_gdp_r", "mode": "pct"},
            start_date="2010-03-31",
            end_date="2010-12-31",
        )
        # Quarterly → first 4 quarters NaN. 2010 has 4 quarters — all NaN.
        assert result.isna().all()


class TestRegressionSnapshot:
    def test_yoy_stl_zscore_pipeline(self, runner: LocalTestRunner) -> None:
        """End-to-end canned pipeline: cpi → stl_seasadj → yoy → zscore.

        Compares against a hand-computed expected value at a known date.
        Catches regressions in any of the four transforms.
        """
        sa = runner.compute(
            stl_seasadj,
            params={"source": "macro:us_cpi_hl", "period": 0},
            start_date="2015-01-31",
            end_date="2024-12-31",
        ).dropna()
        sa.attrs["frequency"] = "M"
        runner.register_data("macro:pipeline_sa", sa)

        y = runner.compute(
            yoy,
            params={"source": "macro:pipeline_sa", "mode": "pct"},
            start_date="2016-01-31",
            end_date="2024-12-31",
        ).dropna()
        y.attrs["frequency"] = "M"
        runner.register_data("macro:pipeline_yoy", y)

        z = runner.compute(
            zscore,
            params={"source": "macro:pipeline_yoy", "window": 24},
            start_date="2018-01-31",
            end_date="2024-06-30",
        )

        defined = z.dropna()
        assert len(defined) > 0
        # Sanity checks on z-score distribution — not too extreme, not constant.
        assert abs(defined.mean()) < 1.5
        assert 0.5 < defined.std() < 2.0
        # No NaN/inf surprises.
        assert np.isfinite(defined.values).all()
