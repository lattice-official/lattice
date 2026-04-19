"""Rebase and winsorize.

- :func:`rebase` — rescale a series so the value at ``ref_date`` equals
  ``base`` (default 100). Standard for index comparison.
- :func:`winsorize` — clip to a (lower, upper) quantile range. Two modes:
  ``static`` (full-sample quantile) or ``rolling`` (rolling-window quantile).
"""

from datetime import date

import pandas as pd

from lattice_sdk import Dep, Lookback, Param, calculation


_VALID_WINSORIZE_MODES = {"static", "rolling"}


def _coerce_ref_date(ref_date: str | date) -> pd.Timestamp:
    return pd.Timestamp(ref_date)


@calculation(
    lookback=Lookback(0, "bd"),
    description="Rescale series so value at ref_date equals base (default 100). "
                "Nearest-previous lookup if ref_date not in index.",
)
def rebase(
    series: pd.Series = Dep(source=Param("source"), align="inner"),
    ref_date: str = Param("ref_date"),
    base: float = Param("base"),
) -> pd.Series:
    ts = _coerce_ref_date(ref_date)
    idx = series.index
    if len(idx) == 0 or ts < idx[0]:
        raise ValueError(
            f"ref_date {ts.date()} precedes the series' first observation "
            f"({idx[0].date() if len(idx) > 0 else 'empty'})"
        )
    loc = idx.searchsorted(ts, side="right") - 1
    ref_value = series.iloc[loc]
    if ref_value == 0 or pd.isna(ref_value):
        raise ValueError(
            f"ref_date {ts.date()} resolves to a zero/NaN value; "
            f"cannot rebase to {base}"
        )
    return series / ref_value * base


@calculation(
    lookback_param="window",
    description="Clip values to a (lower, upper) quantile range. Modes: static, rolling.",
)
def winsorize(
    series: pd.Series = Dep(source=Param("source"), align="inner"),
    lower: float = Param("lower"),
    upper: float = Param("upper"),
    mode: str = Param("mode"),
    window: int = Param("window"),
) -> pd.Series:
    if mode not in _VALID_WINSORIZE_MODES:
        raise ValueError(
            f"unknown mode {mode!r}; expected one of {sorted(_VALID_WINSORIZE_MODES)}"
        )
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError(
            f"require 0 <= lower ({lower}) < upper ({upper}) <= 1"
        )

    if mode == "static":
        lo = series.quantile(lower)
        hi = series.quantile(upper)
        return series.clip(lower=lo, upper=hi)

    if window <= 0:
        raise ValueError("winsorize mode='rolling' requires window > 0")
    lo = series.rolling(window=window, min_periods=window).quantile(lower)
    hi = series.rolling(window=window, min_periods=window).quantile(upper)
    return series.clip(lower=lo, upper=hi)
