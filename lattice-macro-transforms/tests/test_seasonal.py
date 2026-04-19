"""Tests for seasonal adjustment — STL default, X-13 optional."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from lattice_macro_transforms.seasonal import (
    X13BinaryMissingError,
    stl_seasadj,
    x13_seasadj,
)


class TestSTL:
    def test_removes_seasonal_component(self, monthly_seasonal: pd.Series) -> None:
        """SA series should approximate the pure trend (std << input std)."""
        sa = stl_seasadj(series=monthly_seasonal, period=0)
        # Compare second differences — if seasonality is gone, trend is nearly
        # smooth and second differences have small std relative to input.
        input_std = monthly_seasonal.diff().diff().std()
        sa_std = sa.diff().diff().std()
        assert sa_std < 0.5 * input_std

    def test_preserves_length(self, monthly_seasonal: pd.Series) -> None:
        sa = stl_seasadj(series=monthly_seasonal, period=0)
        assert len(sa) == len(monthly_seasonal)
        assert (sa.index == monthly_seasonal.index).all()

    def test_custom_period(self, monthly_seasonal: pd.Series) -> None:
        """Explicit period=12 matches the auto-picked default for M."""
        sa_default = stl_seasadj(series=monthly_seasonal, period=0)
        sa_explicit = stl_seasadj(series=monthly_seasonal, period=12)
        pd.testing.assert_series_equal(sa_default, sa_explicit)

    def test_minimum_sample(self) -> None:
        """Short series raises rather than producing garbage."""
        idx = pd.date_range("2023-01-31", periods=20, freq="ME")
        series = pd.Series(np.arange(20, dtype=float), index=idx)
        series.attrs["frequency"] = "M"
        with pytest.raises(ValueError, match="at least 3 full periods"):
            stl_seasadj(series=series, period=0)

    def test_unsupported_frequency_raises(self) -> None:
        idx = pd.bdate_range("2020-01-02", periods=200)
        series = pd.Series(np.arange(200, dtype=float), index=idx)
        series.attrs["frequency"] = "D"
        with pytest.raises(ValueError, match="Seasonal adjustment is not defined"):
            stl_seasadj(series=series, period=0)


class TestX13:
    def test_raises_actionable_error_when_binary_missing(
        self,
        monthly_seasonal: pd.Series,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Binary not on PATH and X13PATH unset → clear error with install URL."""
        monkeypatch.delenv("X13PATH", raising=False)
        # Stub shutil.which so a real installation doesn't accidentally pass.
        import lattice_macro_transforms.seasonal as seasonal_mod

        monkeypatch.setattr(seasonal_mod, "_locate_x13", lambda: None)

        with pytest.raises(X13BinaryMissingError) as exc:
            x13_seasadj(series=monthly_seasonal)
        assert "census.gov" in str(exc.value).lower()


@pytest.mark.skipif(
    os.environ.get("X13PATH") is None,
    reason="X-13 binary not installed; set X13PATH to run",
)
class TestX13Real:
    def test_runs_against_real_binary(self, monthly_seasonal: pd.Series) -> None:
        sa = x13_seasadj(series=monthly_seasonal)
        assert len(sa) == len(monthly_seasonal)
