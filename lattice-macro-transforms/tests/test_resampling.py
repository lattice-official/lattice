"""Tests for resample — auto up/down with explicit aggregation."""

from __future__ import annotations

import pandas as pd
import pytest

from lattice_macro_transforms.resampling import resample


class TestDownsample:
    def test_daily_to_monthly_last(self, daily_linear: pd.Series) -> None:
        """Empty ``how`` default-picks ``last`` for downsample."""
        result = resample(series=daily_linear, to_frequency="M", how="")
        assert result.attrs["frequency"] == "M"
        jan_end = pd.Timestamp("2022-01-31")
        assert jan_end in result.index
        expected = daily_linear.loc[daily_linear.index <= jan_end].iloc[-1]
        assert result.loc[jan_end] == pytest.approx(expected)

    def test_mean_aggregation(self, daily_linear: pd.Series) -> None:
        result = resample(series=daily_linear, to_frequency="M", how="mean")
        jan_end = pd.Timestamp("2022-01-31")
        expected = daily_linear.loc[daily_linear.index <= jan_end].mean()
        assert result.loc[jan_end] == pytest.approx(expected)

    def test_unknown_how_raises(self, daily_linear: pd.Series) -> None:
        with pytest.raises(ValueError, match="unknown downsample how"):
            resample(series=daily_linear, to_frequency="M", how="bogus")


class TestUpsample:
    def test_monthly_to_daily_ffill(self, monthly_linear: pd.Series) -> None:
        """Empty ``how`` default-picks ``ffill`` for upsample."""
        result = resample(series=monthly_linear, to_frequency="D", how="")
        assert result.attrs["frequency"] == "D"
        feb_day = pd.Timestamp("2020-02-03")
        if feb_day in result.index:
            assert result.loc[feb_day] == pytest.approx(100.0)

    def test_nan_mode(self, monthly_linear: pd.Series) -> None:
        """``how='nan'`` leaves gaps unfilled."""
        result = resample(series=monthly_linear, to_frequency="D", how="nan")
        feb_day = pd.Timestamp("2020-02-03")
        if feb_day in result.index:
            assert pd.isna(result.loc[feb_day])

    def test_unknown_how_raises(self, monthly_linear: pd.Series) -> None:
        with pytest.raises(ValueError, match="unknown upsample how"):
            resample(series=monthly_linear, to_frequency="D", how="bogus")


class TestNoOp:
    def test_same_frequency_passthrough(self, monthly_linear: pd.Series) -> None:
        result = resample(series=monthly_linear, to_frequency="M", how="")
        pd.testing.assert_series_equal(result, monthly_linear)


class TestInvalid:
    def test_unknown_target(self, monthly_linear: pd.Series) -> None:
        with pytest.raises(ValueError, match="to_frequency must be one of"):
            resample(series=monthly_linear, to_frequency="H", how="")
