"""Trend/cycle decomposition filters — Hodrick-Prescott, Baxter-King, Christiano-Fitzgerald.

Split-output filters (HP returns trend+cycle) ship as separate calcs per
output component: ``hp_trend`` and ``hp_cycle``. This keeps each calc's
output a single ``pd.Series`` (the engine doesn't yet support multi-value
outputs — deferred to Phase 4).

**HP filter endpoint bias.** Hamilton (2018) showed the HP filter produces
spurious dynamics at series endpoints and should not be used for real-time
forecasting. Use it for historical decomposition, not nowcasting.
"""

import pandas as pd

from lattice_sdk import Dep, Lookback, Param, calculation


@calculation(
    lookback=Lookback(0, "bd"),
    description="Hodrick-Prescott trend component. lamb default 1600 (quarterly). "
                "Hamilton (2018) endpoint-bias caveat applies — not recommended for real-time.",
)
def hp_trend(
    series: pd.Series = Dep(source=Param("source"), align="inner"),
    lamb: float = Param("lamb"),
) -> pd.Series:
    from statsmodels.tsa.filters.hp_filter import hpfilter

    clean = series.dropna().astype(float)
    _, trend = hpfilter(clean, lamb=lamb)
    return trend.reindex(series.index)


@calculation(
    lookback=Lookback(0, "bd"),
    description="Hodrick-Prescott cycle component. lamb default 1600 (quarterly). "
                "Hamilton (2018) endpoint-bias caveat applies.",
)
def hp_cycle(
    series: pd.Series = Dep(source=Param("source"), align="inner"),
    lamb: float = Param("lamb"),
) -> pd.Series:
    from statsmodels.tsa.filters.hp_filter import hpfilter

    clean = series.dropna().astype(float)
    cycle, _ = hpfilter(clean, lamb=lamb)
    return cycle.reindex(series.index)


@calculation(
    lookback=Lookback(12, "obs"),
    description="Baxter-King band-pass filter. Extracts cycles between periods low and high.",
)
def bk_filter(
    series: pd.Series = Dep(source=Param("source"), align="inner"),
    low: int = Param("low"),
    high: int = Param("high"),
    K: int = Param("K"),
) -> pd.Series:
    from statsmodels.tsa.filters.bk_filter import bkfilter

    clean = series.dropna().astype(float)
    filtered = bkfilter(clean, low=low, high=high, K=K)
    return pd.Series(filtered, index=clean.index[K:-K]).reindex(series.index)


@calculation(
    lookback=Lookback(0, "bd"),
    description="Christiano-Fitzgerald band-pass filter. Extracts cycles between periods low and high.",
)
def cf_filter(
    series: pd.Series = Dep(source=Param("source"), align="inner"),
    low: int = Param("low"),
    high: int = Param("high"),
    drift: bool = Param("drift"),
) -> pd.Series:
    from statsmodels.tsa.filters.cf_filter import cffilter

    clean = series.dropna().astype(float)
    cycle, _ = cffilter(clean, low=low, high=high, drift=drift)
    return cycle.reindex(series.index)
