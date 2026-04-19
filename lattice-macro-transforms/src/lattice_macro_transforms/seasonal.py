"""Seasonal adjustment — STL (default) and X-13ARIMA-SEATS (optional).

STL is the default research-grade path (``statsmodels`` only, no external
binary). X-13 is publication-grade but requires the Census Bureau binary —
if it isn't installed the ``x13_seasadj`` calc raises :class:`X13BinaryMissingError`
with the install URL.
"""

import os
import shutil

import pandas as pd

from lattice_sdk import Dep, Lookback, Param, calculation

from lattice_macro_transforms._freq import read_frequency, stl_default_period


X13_INSTALL_URL = (
    "https://www.census.gov/data/software/x13as.html "
    "(set X13PATH env var to the directory containing x13as executables)."
)


class X13BinaryMissingError(RuntimeError):
    """Raised when the Census Bureau X-13 binary is not available on the PATH.

    The STL-based :func:`stl_seasadj` is the recommended default and has no
    external dependencies. Use X-13 only for publication-grade seasonal
    adjustment (trading-day effects, outlier detection, holiday regressors).
    """

    def __init__(self) -> None:
        super().__init__(
            "X-13ARIMA-SEATS binary not found. Install from the Census "
            f"Bureau: {X13_INSTALL_URL}"
        )


def _minimum_sample(series: pd.Series, period: int) -> None:
    if len(series) < 3 * period:
        raise ValueError(
            f"Seasonal adjustment needs at least 3 full periods "
            f"(3 * {period} = {3 * period} observations); got {len(series)}."
        )


def _locate_x13() -> str | None:
    """Return a path to the X-13 binary or ``None`` if not found."""
    env = os.environ.get("X13PATH")
    if env:
        for name in ("x13as", "x13ashtml", "x13as.exe"):
            candidate = os.path.join(env, name)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
    for name in ("x13as", "x13ashtml"):
        found = shutil.which(name)
        if found:
            return found
    return None


@calculation(
    lookback=Lookback(36, "obs"),
    description="STL-based seasonal adjustment: returns series - seasonal component.",
)
def stl_seasadj(
    series: pd.Series = Dep(source=Param("source"), align="inner"),
    period: int = Param("period"),
) -> pd.Series:
    """Return the seasonally-adjusted component via STL decomposition.

    ``period=0`` auto-selects from the producer's frequency (12 for M, 4 for
    Q, 52 for W). STL is the default research-grade SA; use :func:`x13_seasadj`
    for publication-grade output.
    """
    from statsmodels.tsa.seasonal import STL

    freq = read_frequency(series)
    resolved_period = period if period > 0 else stl_default_period(freq)
    _minimum_sample(series, resolved_period)

    clean = series.dropna().astype(float)
    stl = STL(clean, period=resolved_period, robust=True).fit()
    seasadj = clean - stl.seasonal
    return seasadj.reindex(series.index)


@calculation(
    lookback=Lookback(36, "obs"),
    description="X-13ARIMA-SEATS seasonal adjustment (optional Census binary). Publication-grade.",
)
def x13_seasadj(
    series: pd.Series = Dep(source=Param("source"), align="inner"),
) -> pd.Series:
    """Return the seasonally-adjusted series via X-13ARIMA-SEATS.

    Requires the external Census X-13 binary on ``PATH`` or pointed to by
    ``X13PATH``. Raises :class:`X13BinaryMissingError` otherwise.
    """
    from statsmodels.tsa.x13 import x13_arima_analysis

    freq = read_frequency(series)
    _minimum_sample(series, stl_default_period(freq))

    x13_binary = _locate_x13()
    if x13_binary is None:
        raise X13BinaryMissingError

    clean = series.dropna().astype(float)
    x13_path = os.environ.get("X13PATH") or os.path.dirname(x13_binary)
    result = x13_arima_analysis(clean, x12path=x13_path, outlier=True)
    return result.seasadj.reindex(series.index)
