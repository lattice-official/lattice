"""Tests for diff transforms — yoy / mom / qoq / wow / log_diff / saar."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from lattice_macro_transforms.diffs import (
    log_diff,
    mom,
    qoq,
    saar,
    wow,
    yoy,
)


# ---------------------------------------------------------------------------
# YoY
# ---------------------------------------------------------------------------


class TestYoY:
    def test_monthly_shifts_12(self, monthly_constant_growth: pd.Series) -> None:
        """YoY on monthly picks period=12. 1% per month → ~12.68% YoY."""
        result = yoy(series=monthly_constant_growth, mode="pct")
        assert math.isnan(result.iloc[11])
        assert result.iloc[12] == pytest.approx(1.01 ** 12 - 1, rel=1e-10)

    def test_quarterly_shifts_4(self, quarterly_constant_growth: pd.Series) -> None:
        result = yoy(series=quarterly_constant_growth, mode="pct")
        assert math.isnan(result.iloc[3])
        assert result.iloc[4] == pytest.approx(1.01 ** 4 - 1, rel=1e-10)

    def test_weekly_shifts_52(self, weekly_linear: pd.Series) -> None:
        result = yoy(series=weekly_linear, mode="diff")
        assert result.iloc[52] == pytest.approx(52.0)

    def test_log_mode(self, monthly_constant_growth: pd.Series) -> None:
        result = yoy(series=monthly_constant_growth, mode="log")
        expected = 12 * math.log(1.01)
        assert result.iloc[12] == pytest.approx(expected, rel=1e-10)

    def test_diff_mode(self, monthly_linear: pd.Series) -> None:
        result = yoy(series=monthly_linear, mode="diff")
        assert result.iloc[12] == pytest.approx(12.0)

    def test_unknown_mode_raises(self, monthly_linear: pd.Series) -> None:
        with pytest.raises(ValueError, match="unknown mode"):
            yoy(series=monthly_linear, mode="bogus")

    def test_missing_freq_defaults_daily(self) -> None:
        """No attrs['frequency'] → defaults to D, shift=252bd."""
        idx = pd.bdate_range("2022-01-03", periods=300)
        series = pd.Series(np.arange(100.0, 400.0), index=idx)
        result = yoy(series=series, mode="diff")
        assert result.iloc[252] == pytest.approx(252.0)


# ---------------------------------------------------------------------------
# MoM / QoQ / WoW
# ---------------------------------------------------------------------------


class TestMoM:
    def test_monthly_shifts_1(self, monthly_constant_growth: pd.Series) -> None:
        result = mom(series=monthly_constant_growth, mode="pct")
        assert result.iloc[1] == pytest.approx(0.01, rel=1e-10)

    def test_quarterly_raises(self, quarterly_linear: pd.Series) -> None:
        with pytest.raises(ValueError, match="MOM is not defined"):
            mom(series=quarterly_linear, mode="pct")


class TestQoQ:
    def test_quarterly_shifts_1(self, quarterly_constant_growth: pd.Series) -> None:
        result = qoq(series=quarterly_constant_growth, mode="pct")
        assert result.iloc[1] == pytest.approx(0.01, rel=1e-10)

    def test_monthly_shifts_3(self, monthly_constant_growth: pd.Series) -> None:
        result = qoq(series=monthly_constant_growth, mode="pct")
        assert result.iloc[3] == pytest.approx(1.01 ** 3 - 1, rel=1e-10)


class TestWoW:
    def test_weekly_shifts_1(self, weekly_linear: pd.Series) -> None:
        result = wow(series=weekly_linear, mode="diff")
        assert result.iloc[1] == pytest.approx(1.0)

    def test_quarterly_raises(self, quarterly_linear: pd.Series) -> None:
        with pytest.raises(ValueError, match="WOW is not defined"):
            wow(series=quarterly_linear, mode="pct")


# ---------------------------------------------------------------------------
# log_diff
# ---------------------------------------------------------------------------


class TestLogDiff:
    def test_constant_growth(self, monthly_constant_growth: pd.Series) -> None:
        result = log_diff(series=monthly_constant_growth)
        assert result.iloc[1] == pytest.approx(math.log(1.01), rel=1e-10)


# ---------------------------------------------------------------------------
# SAAR
# ---------------------------------------------------------------------------


class TestSAAR:
    def test_quarterly_factor_4(self, quarterly_constant_growth: pd.Series) -> None:
        result = saar(series=quarterly_constant_growth)
        assert result.iloc[1] == pytest.approx(1.01 ** 4 - 1, rel=1e-10)

    def test_monthly_factor_12(self, monthly_constant_growth: pd.Series) -> None:
        result = saar(series=monthly_constant_growth)
        assert result.iloc[1] == pytest.approx(1.01 ** 12 - 1, rel=1e-10)

    def test_weekly_factor_52(self, weekly_linear: pd.Series) -> None:
        result = saar(series=weekly_linear)
        assert len(result) == len(weekly_linear)
        assert math.isnan(result.iloc[0])

    def test_daily_raises(self, daily_linear: pd.Series) -> None:
        with pytest.raises(ValueError, match="SAAR is not defined"):
            saar(series=daily_linear)
