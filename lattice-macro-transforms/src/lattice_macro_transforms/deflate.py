"""Deflate nominal → real.

Two-input transform: nominal series + price deflator (CPI, PCE deflator,
GDP deflator). Deflator is aligned via ``asof`` so a monthly CPI can
deflate a daily nominal series without requiring explicit resampling.

Modes:

- ``divide`` — ``nominal / deflator * 100``.  Level in real (base-100) units.
- ``log_diff`` — ``log(nominal) - log(deflator)``.  Real-rate proxy.
"""

import numpy as np
import pandas as pd

from lattice_sdk import Dep, Lookback, Param, calculation


_VALID_METHODS = {"divide", "log_diff"}


@calculation(
    lookback=Lookback(0, "bd"),
    description="Deflate nominal to real using a price index. Modes: divide, log_diff.",
)
def deflate(
    nominal: pd.Series = Dep(source=Param("nominal"), align="inner"),
    deflator: pd.Series = Dep(source=Param("deflator"), align="asof"),
    method: str = Param("method"),
) -> pd.Series:
    if method == "divide":
        return nominal / deflator * 100.0
    if method == "log_diff":
        return np.log(nominal) - np.log(deflator)
    raise ValueError(
        f"unknown method {method!r}; expected one of {sorted(_VALID_METHODS)}"
    )
