"""Tests for deflate — nominal/deflator with asof join."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from lattice_macro_transforms.deflate import deflate


def _series(freq: str, index: pd.DatetimeIndex, values: np.ndarray) -> pd.Series:
    s = pd.Series(values, index=index)
    s.attrs["frequency"] = freq
    return s


class TestDeflate:
    def test_divide_default(self) -> None:
        idx = pd.date_range("2024-01-31", periods=5, freq="ME")
        nominal = _series("M", idx, np.array([100.0, 105.0, 110.0, 115.0, 120.0]))
        deflator = _series("M", idx, np.array([100.0, 102.0, 104.0, 106.0, 108.0]))
        result = deflate(nominal=nominal, deflator=deflator, method="divide")
        expected = nominal / deflator * 100.0
        pd.testing.assert_series_equal(result, expected)

    def test_log_diff_mode(self) -> None:
        idx = pd.date_range("2024-01-31", periods=3, freq="ME")
        nominal = _series("M", idx, np.array([100.0, 200.0, 400.0]))
        deflator = _series("M", idx, np.array([100.0, 100.0, 100.0]))
        result = deflate(nominal=nominal, deflator=deflator, method="log_diff")
        assert result.iloc[0] == pytest.approx(0.0)
        assert result.iloc[1] == pytest.approx(math.log(2.0))
        assert result.iloc[2] == pytest.approx(math.log(4.0))

    def test_unknown_method_raises(self) -> None:
        idx = pd.date_range("2024-01-31", periods=3, freq="ME")
        s = _series("M", idx, np.ones(3))
        with pytest.raises(ValueError, match="unknown method"):
            deflate(nominal=s, deflator=s, method="bogus")
