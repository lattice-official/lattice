"""Starter calculations — replace these with your own."""

import pandas as pd

from lattice_sdk import Dep, Param, calculation


@calculation(lookback=0, description="Multiply a series by a constant factor")
def scaled(
    data: pd.Series = Dep(source=Param("source")),
    factor: float = Param("factor"),
) -> pd.Series:
    return data * factor


@calculation(
    lookback_param="window",
    description="Difference between current value and value N days ago",
)
def rolling_change(
    data: pd.Series = Dep(source=Param("source")),
    window: int = Param("window"),
) -> pd.Series:
    return data - data.shift(window)
