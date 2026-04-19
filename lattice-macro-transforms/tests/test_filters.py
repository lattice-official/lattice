"""Tests for trend/cycle filters — HP, BK, CF."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lattice_macro_transforms.filters import (
    bk_filter,
    cf_filter,
    hp_cycle,
    hp_trend,
)


class TestHP:
    def test_trend_plus_cycle_equals_input(self, monthly_seasonal: pd.Series) -> None:
        """Canonical HP decomposition: series = trend + cycle."""
        trend = hp_trend(series=monthly_seasonal, lamb=1600.0)
        cycle = hp_cycle(series=monthly_seasonal, lamb=1600.0)
        reconstructed = trend + cycle
        merged = pd.concat(
            {"reconstructed": reconstructed, "original": monthly_seasonal}, axis=1
        ).dropna()
        np.testing.assert_allclose(
            merged["reconstructed"].values,
            merged["original"].values,
            atol=1e-8,
        )

    def test_trend_is_smoother_than_input(self, monthly_seasonal: pd.Series) -> None:
        trend = hp_trend(series=monthly_seasonal, lamb=1600.0)
        input_var = monthly_seasonal.diff().diff().std()
        trend_var = trend.diff().diff().std()
        assert trend_var < 0.3 * input_var

    def test_lamb_parameter_changes_smoothness(
        self, monthly_seasonal: pd.Series
    ) -> None:
        trend_low = hp_trend(series=monthly_seasonal, lamb=100.0)
        trend_high = hp_trend(series=monthly_seasonal, lamb=1_000_000.0)
        assert trend_high.diff().diff().std() < trend_low.diff().diff().std()


class TestBK:
    def test_preserves_input_length(self, monthly_seasonal: pd.Series) -> None:
        filtered = bk_filter(series=monthly_seasonal, low=6, high=32, K=12)
        assert len(filtered) == len(monthly_seasonal)

    def test_edge_nans(self, monthly_seasonal: pd.Series) -> None:
        """BK filter loses K observations at each end."""
        filtered = bk_filter(series=monthly_seasonal, low=6, high=32, K=12)
        assert filtered.iloc[:12].isna().all()
        assert filtered.iloc[-12:].isna().all()


class TestCF:
    def test_preserves_input_length(self, monthly_seasonal: pd.Series) -> None:
        filtered = cf_filter(series=monthly_seasonal, low=6, high=32, drift=True)
        assert len(filtered) == len(monthly_seasonal)
