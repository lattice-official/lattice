"""Change series frequency — downsample or upsample with explicit aggregation.

Direction is auto-detected from the producer's frequency vs ``to_frequency``:

- **Downsample** (higher → lower, e.g. D→M): ``how`` ∈ ``{last, mean, sum, first, min, max}``.
- **Upsample** (lower → higher, e.g. M→D): ``how`` ∈ ``{ffill, bfill, interp, nan}``.

``how=""`` picks the direction-appropriate default: ``last`` for downsample,
``ffill`` for upsample.
"""

from typing import cast

import pandas as pd

from lattice_sdk import Dep, Lookback, Param, calculation

from lattice_macro_transforms._freq import read_frequency


_PANDAS_FREQ: dict[str, str] = {
    "D": "B",
    "W": "W-FRI",
    "M": "ME",
    "Q": "QE",
    "A": "YE",
}

_FREQ_RANK: dict[str, int] = {"D": 0, "W": 1, "M": 2, "Q": 3, "A": 4}

_VALID_DOWNSAMPLE = {"last", "mean", "sum", "first", "min", "max"}
_VALID_UPSAMPLE = {"ffill", "bfill", "interp", "nan"}


def _direction(src: str, dst: str) -> str:
    if src == dst:
        return "same"
    return "down" if _FREQ_RANK[src] < _FREQ_RANK[dst] else "up"


def _downsample(series: pd.Series, dst_pd_freq: str, how: str) -> pd.Series:
    resampler = series.resample(dst_pd_freq)
    fn = getattr(resampler, how, None)
    if fn is None:
        raise ValueError(
            f"unknown downsample how={how!r}; expected {sorted(_VALID_DOWNSAMPLE)}"
        )
    return cast(pd.Series, fn())


def _upsample(series: pd.Series, dst_pd_freq: str, how: str) -> pd.Series:
    resampled = series.resample(dst_pd_freq)
    if how == "ffill":
        return cast(pd.Series, resampled.ffill())
    if how == "bfill":
        return cast(pd.Series, resampled.bfill())
    if how == "interp":
        return cast(pd.Series, resampled.interpolate())
    if how == "nan":
        return cast(pd.Series, resampled.asfreq())
    raise ValueError(
        f"unknown upsample how={how!r}; expected {sorted(_VALID_UPSAMPLE)}"
    )


@calculation(
    lookback=Lookback(0, "bd"),
    frequency="D",  # placeholder; resample output attrs are overridden below
    description="Change series frequency. Auto down- or up-sample based on to_frequency vs source.",
)
def resample(
    series: pd.Series = Dep(source=Param("source"), align="inner"),
    to_frequency: str = Param("to_frequency"),
    how: str = Param("how"),
) -> pd.Series:
    src_freq = read_frequency(series)
    if to_frequency not in _PANDAS_FREQ:
        raise ValueError(
            f"to_frequency must be one of {sorted(_PANDAS_FREQ)}, got {to_frequency!r}"
        )

    direction = _direction(src_freq, to_frequency)
    if direction == "same":
        return series

    dst_pd_freq = _PANDAS_FREQ[to_frequency]

    if direction == "down":
        resolved_how = how or "last"
        result = _downsample(series.dropna(), dst_pd_freq, resolved_how)
    else:
        resolved_how = how or "ffill"
        result = _upsample(series.dropna(), dst_pd_freq, resolved_how)

    result.attrs["frequency"] = to_frequency
    return result
