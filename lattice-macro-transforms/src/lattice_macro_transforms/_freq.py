"""Shared frequency helpers.

All transforms that need a shift count or annualization factor read the
producer's declared frequency from ``series.attrs["frequency"]`` (populated
by the worker harness from the resolved DAG). Fallback to ``"D"`` keeps
pre-Step-18 callers working.
"""

import pandas as pd


_VALID_FREQUENCIES = frozenset({"D", "W", "M", "Q", "A"})

# Period shifts per frequency, keyed by change type.
# "D" uses business-day counts (252 bd/y, 21 bd/mo, ~5 bd/wk).
_SHIFT_TABLE: dict[str, dict[str, int]] = {
    "yoy": {"D": 252, "W": 52, "M": 12, "Q": 4, "A": 1},
    "mom": {"D": 21, "W": 4, "M": 1},
    "qoq": {"D": 63, "W": 13, "M": 3, "Q": 1},
    "wow": {"D": 5, "W": 1},
}

# SAAR annualization: number of periods in a year for the producer's freq.
# Daily SAAR is undefined for daily flows (not standard); annual trivially = 1.
_SAAR_FACTOR: dict[str, int] = {"W": 52, "M": 12, "Q": 4}


def read_frequency(series: pd.Series) -> str:
    """Return the series' declared frequency; defaults to ``"D"``."""
    freq = series.attrs.get("frequency", "D")
    if freq not in _VALID_FREQUENCIES:
        raise ValueError(
            f"Unsupported series frequency {freq!r}; expected one of "
            f"{sorted(_VALID_FREQUENCIES)}"
        )
    return freq


def shift_for(freq: str, change: str) -> int:
    """Return the shift count for *change* (``yoy``/``mom``/``qoq``/``wow``) at *freq*."""
    table = _SHIFT_TABLE[change]
    if freq not in table:
        raise ValueError(
            f"{change.upper()} is not defined for frequency {freq!r}; "
            f"supported: {sorted(table)}"
        )
    return table[freq]


def saar_factor(freq: str) -> int:
    """Return the annualization factor for SAAR at *freq*.

    Raises for ``"D"`` (not standard — daily flows don't have a meaningful
    seasonally-adjusted annualized rate) and ``"A"`` (already annual).
    """
    if freq not in _SAAR_FACTOR:
        raise ValueError(
            f"SAAR is not defined for frequency {freq!r}; "
            f"supported: {sorted(_SAAR_FACTOR)}"
        )
    return _SAAR_FACTOR[freq]


def stl_default_period(freq: str) -> int:
    """Return the default STL seasonal period for *freq*."""
    table = {"M": 12, "Q": 4, "W": 52}
    if freq not in table:
        raise ValueError(
            f"Seasonal adjustment is not defined for frequency {freq!r}; "
            f"supported: {sorted(table)}"
        )
    return table[freq]
