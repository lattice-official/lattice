"""Difference transforms — yoy / mom / qoq / wow / log_diff / saar.

Every transform reads the producer's declared frequency from
``series.attrs["frequency"]`` and picks the shift count or annualization
factor automatically. A monthly YoY shifts 12; a quarterly YoY shifts 4;
no runtime ``periods`` parameter is required.
"""

import numpy as np
import pandas as pd

from lattice_sdk import Dep, Lookback, Param, calculation

from lattice_macro_transforms._freq import (
    read_frequency,
    saar_factor,
    shift_for,
)


_VALID_MODES = {"pct", "log", "diff"}


def _apply_mode(series: pd.Series, periods: int, mode: str) -> pd.Series:
    if mode == "pct":
        return series.pct_change(periods)
    if mode == "log":
        return np.log(series).diff(periods)
    if mode == "diff":
        return series.diff(periods)
    raise ValueError(f"unknown mode {mode!r}; expected one of {sorted(_VALID_MODES)}")


@calculation(
    lookback=Lookback(1, "obs"),
    description="Year-over-year change. Frequency-aware shift (12 for M, 4 for Q, 52 for W, 252 bd for D).",
)
def yoy(
    series: pd.Series = Dep(source=Param("source"), align="inner"),
    mode: str = Param("mode"),
) -> pd.Series:
    freq = read_frequency(series)
    periods = shift_for(freq, "yoy")
    return _apply_mode(series, periods, mode)


@calculation(
    lookback=Lookback(1, "obs"),
    description="Month-over-month change (supports D/W/M). Frequency-aware shift.",
)
def mom(
    series: pd.Series = Dep(source=Param("source"), align="inner"),
    mode: str = Param("mode"),
) -> pd.Series:
    freq = read_frequency(series)
    periods = shift_for(freq, "mom")
    return _apply_mode(series, periods, mode)


@calculation(
    lookback=Lookback(1, "obs"),
    description="Quarter-over-quarter change (supports D/W/M/Q). Frequency-aware shift.",
)
def qoq(
    series: pd.Series = Dep(source=Param("source"), align="inner"),
    mode: str = Param("mode"),
) -> pd.Series:
    freq = read_frequency(series)
    periods = shift_for(freq, "qoq")
    return _apply_mode(series, periods, mode)


@calculation(
    lookback=Lookback(1, "obs"),
    description="Week-over-week change (supports D/W). Frequency-aware shift.",
)
def wow(
    series: pd.Series = Dep(source=Param("source"), align="inner"),
    mode: str = Param("mode"),
) -> pd.Series:
    freq = read_frequency(series)
    periods = shift_for(freq, "wow")
    return _apply_mode(series, periods, mode)


@calculation(
    lookback=Lookback(1, "obs"),
    description="Log first-difference: log(x_t) - log(x_{t-1}).",
)
def log_diff(
    series: pd.Series = Dep(source=Param("source"), align="inner"),
) -> pd.Series:
    return np.log(series).diff()


@calculation(
    lookback=Lookback(1, "obs"),
    description="Seasonally-adjusted annualized rate. Annualization factor from producer frequency (12 M, 4 Q, 52 W).",
)
def saar(
    series: pd.Series = Dep(source=Param("source"), align="inner"),
) -> pd.Series:
    freq = read_frequency(series)
    factor = saar_factor(freq)
    return (1 + series.pct_change()) ** factor - 1
