"""Return calculations."""

import numpy as np
import pandas as pd

from lattice_sdk import Dep, Param, calculation


@calculation(lookback=1, description="Simple daily returns (percentage change)")
def simple_returns(
    data: pd.Series = Dep(source=Param("source")),
) -> pd.Series:
    return data.pct_change()


@calculation(lookback=1, description="Logarithmic daily returns")
def log_returns(
    data: pd.Series = Dep(source=Param("source")),
) -> pd.Series:
    return np.log(data / data.shift(1))


@calculation(lookback=0, description="Cumulative returns from first date")
def cumulative_returns(
    data: pd.Series = Dep(source=Param("source")),
) -> pd.Series:
    return (data / data.iloc[0]) - 1
