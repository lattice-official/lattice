"""Shared fixtures: synthetic series with known closed-form properties."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _series(freq_label: str, index: pd.DatetimeIndex, values: np.ndarray) -> pd.Series:
    s = pd.Series(values, index=index)
    s.attrs["frequency"] = freq_label
    return s


@pytest.fixture
def monthly_linear() -> pd.Series:
    """Monthly series, values 100, 101, 102, ... for 60 months."""
    idx = pd.date_range("2020-01-31", periods=60, freq="ME")
    return _series("M", idx, np.arange(100.0, 160.0))


@pytest.fixture
def monthly_constant_growth() -> pd.Series:
    """Monthly series growing 1% per month from 100."""
    idx = pd.date_range("2020-01-31", periods=60, freq="ME")
    values = 100.0 * (1.01 ** np.arange(60))
    return _series("M", idx, values)


@pytest.fixture
def quarterly_linear() -> pd.Series:
    """Quarterly series, values 100, 101, 102, ... for 20 quarters."""
    idx = pd.date_range("2020-03-31", periods=20, freq="QE")
    return _series("Q", idx, np.arange(100.0, 120.0))


@pytest.fixture
def quarterly_constant_growth() -> pd.Series:
    """Quarterly series growing 1% per quarter from 100."""
    idx = pd.date_range("2020-03-31", periods=20, freq="QE")
    values = 100.0 * (1.01 ** np.arange(20))
    return _series("Q", idx, values)


@pytest.fixture
def weekly_linear() -> pd.Series:
    """Weekly series (Friday anchor), 104 weeks."""
    idx = pd.date_range("2022-01-07", periods=104, freq="W-FRI")
    return _series("W", idx, np.arange(100.0, 204.0))


@pytest.fixture
def daily_linear() -> pd.Series:
    """Business-daily series, 300 days."""
    idx = pd.bdate_range("2022-01-03", periods=300)
    return _series("D", idx, np.arange(100.0, 400.0))


@pytest.fixture
def monthly_seasonal() -> pd.Series:
    """Monthly trend + annual sinusoidal seasonal + noise. Useful for STL tests."""
    n = 120
    idx = pd.date_range("2015-01-31", periods=n, freq="ME")
    t = np.arange(n)
    trend = 100.0 + 0.5 * t
    seasonal = 10.0 * np.sin(2 * np.pi * t / 12)
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 0.5, n)
    return _series("M", idx, trend + seasonal + noise)
