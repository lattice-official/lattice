"""Rolling statistics transforms."""

import pandas as pd

from lattice_sdk import Dep, Param, calculation


@calculation(lookback_param="window", description="Rolling arithmetic mean")
def rolling_mean(
    data: pd.Series = Dep(source=Param("source")),
    window: int = Param("window"),
) -> pd.Series:
    return data.rolling(window=window).mean()


@calculation(lookback_param="window", description="Rolling standard deviation")
def rolling_std(
    data: pd.Series = Dep(source=Param("source")),
    window: int = Param("window"),
) -> pd.Series:
    return data.rolling(window=window).std()


@calculation(lookback_param="window", description="Rolling minimum")
def rolling_min(
    data: pd.Series = Dep(source=Param("source")),
    window: int = Param("window"),
) -> pd.Series:
    return data.rolling(window=window).min()


@calculation(lookback_param="window", description="Rolling maximum")
def rolling_max(
    data: pd.Series = Dep(source=Param("source")),
    window: int = Param("window"),
) -> pd.Series:
    return data.rolling(window=window).max()


@calculation(
    lookback_param="window",
    description="Rolling z-score: (value - rolling_mean) / rolling_std",
)
def zscore(
    data: pd.Series = Dep(source=Param("source")),
    window: int = Param("window"),
) -> pd.Series:
    mean = data.rolling(window=window).mean()
    std = data.rolling(window=window).std()
    return (data - mean) / std


@calculation(lookback_param="window", description="Rolling percentile rank (0-100)")
def percentile_rank(
    data: pd.Series = Dep(source=Param("source")),
    window: int = Param("window"),
) -> pd.Series:
    def _pct_rank(x):
        if len(x) <= 1:
            return 50.0
        return (x.argsort().argsort()[-1] / (len(x) - 1)) * 100

    return data.rolling(window=window).apply(_pct_rank, raw=True)
