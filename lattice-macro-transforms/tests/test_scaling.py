"""Tests for rebase and winsorize."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lattice_macro_transforms.scaling import rebase, winsorize


class TestRebase:
    def test_ref_date_in_index(self, monthly_linear: pd.Series) -> None:
        ref = monthly_linear.index[12]
        result = rebase(series=monthly_linear, ref_date=str(ref.date()), base=100.0)
        assert result.iloc[12] == pytest.approx(100.0)

    def test_custom_base(self, monthly_linear: pd.Series) -> None:
        ref = monthly_linear.index[0]
        result = rebase(
            series=monthly_linear, ref_date=str(ref.date()), base=1000.0
        )
        assert result.iloc[0] == pytest.approx(1000.0)

    def test_ref_date_nearest_previous(self, monthly_linear: pd.Series) -> None:
        """ref_date between two index values → use the previous observation."""
        ref_between = (monthly_linear.index[5] + pd.Timedelta(days=3)).date()
        result = rebase(series=monthly_linear, ref_date=str(ref_between), base=100.0)
        assert result.iloc[5] == pytest.approx(100.0)

    def test_ref_date_before_series_raises(self, monthly_linear: pd.Series) -> None:
        with pytest.raises(ValueError, match="precedes the series"):
            rebase(series=monthly_linear, ref_date="1900-01-01", base=100.0)


class TestWinsorize:
    def test_static_clips_tails(self) -> None:
        idx = pd.date_range("2024-01-01", periods=100, freq="D")
        values = np.concatenate([np.arange(1.0, 99.0), [1000.0, -1000.0]])
        series = pd.Series(values, index=idx)
        result = winsorize(
            series=series, lower=0.01, upper=0.99, mode="static", window=0
        )
        assert result.max() < 1000.0
        assert result.min() > -1000.0

    def test_rolling_mode(self) -> None:
        idx = pd.date_range("2024-01-01", periods=50, freq="D")
        values = np.arange(50.0)
        values[25] = 9999.0
        series = pd.Series(values, index=idx)
        result = winsorize(
            series=series, lower=0.05, upper=0.95, mode="rolling", window=20
        )
        assert result.iloc[25] < 9999.0

    def test_invalid_mode(self) -> None:
        idx = pd.date_range("2024-01-01", periods=5, freq="D")
        series = pd.Series(np.arange(5.0), index=idx)
        with pytest.raises(ValueError, match="unknown mode"):
            winsorize(
                series=series, lower=0.01, upper=0.99, mode="bogus", window=0
            )

    def test_rolling_requires_window(self) -> None:
        idx = pd.date_range("2024-01-01", periods=5, freq="D")
        series = pd.Series(np.arange(5.0), index=idx)
        with pytest.raises(ValueError, match="requires window"):
            winsorize(
                series=series, lower=0.01, upper=0.99, mode="rolling", window=0
            )

    def test_invalid_quantile_bounds(self) -> None:
        idx = pd.date_range("2024-01-01", periods=5, freq="D")
        series = pd.Series(np.arange(5.0), index=idx)
        with pytest.raises(ValueError, match="require"):
            winsorize(series=series, lower=0.9, upper=0.1, mode="static", window=0)
