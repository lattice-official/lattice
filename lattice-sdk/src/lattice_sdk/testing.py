"""Local test runner for in-process calculation execution.

``LocalTestRunner`` lets developers iterate on calculations without
starting the full Lattice engine.  It resolves dependencies recursively,
applies lookback expansion, and trims output to the requested date range —
mirroring the engine's behaviour in a lightweight, in-process setting.

Usage::

    from lattice_sdk.testing import LocalTestRunner

    runner = LocalTestRunner()
    runner.register_data("market_data:aapl_close", my_series)
    runner.register_calculation(rolling_mean)

    result = runner.compute(
        rolling_mean,
        params={"source": "market_data:aapl_close", "window": 20},
        start_date="2024-01-01",
        end_date="2024-12-31",
    )

Note: this module imports ``pandas`` eagerly and must **not** be re-exported
from ``lattice_sdk.__init__`` — doing so would break SDK-7 (no heavy deps
at import time).  Import directly: ``from lattice_sdk.testing import …``.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import pandas as pd  # type: ignore[import-untyped]

from lattice_sdk.descriptors import Param
from lattice_sdk.metadata import DepMetadata, extract_metadata

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_param_value(value: Any, params: dict[str, Any]) -> Any:
    """If *value* is a :class:`Param`, look it up in *params*; else pass through."""
    if isinstance(value, Param):
        if value.name not in params:
            raise ValueError(f"Missing required parameter '{value.name}'")
        return params[value.name]
    return value


def _slice_series(
    series: pd.Series,
    start: pd.Timestamp | None,
    end: pd.Timestamp | None,
) -> pd.Series:
    """Slice *series* to ``[start, end]``, tolerating ``None`` on either side."""
    if start is not None and end is not None:
        return series.loc[start:end]
    if start is not None:
        return series.loc[start:]
    if end is not None:
        return series.loc[:end]
    return series


# ---------------------------------------------------------------------------
# LocalTestRunner
# ---------------------------------------------------------------------------


class LocalTestRunner:
    """Execute calculations in-process for development and testing.

    Lookback expansion uses ``pandas.tseries.offsets.BDay`` (weekday-only
    calendar, no exchange holidays).  If the registered data does not have
    enough history to satisfy the lookback, the available data is silently
    passed — no error is raised.
    """

    def __init__(self) -> None:
        self._data_sources: dict[str, pd.Series] = {}
        self._calculations: dict[str, Callable[..., Any]] = {}

    # -- registration -------------------------------------------------------

    def register_data(self, name: str, data: pd.Series) -> None:
        """Register a mock/test data source (e.g. core market data)."""
        self._data_sources[name] = data

    def register_calculation(self, fn: Callable[..., Any]) -> None:
        """Register a ``@calculation``-decorated function for dependency resolution.

        The function is keyed by its ``@calculation`` name so that ``Dep``
        sources referencing that name can be resolved during :meth:`compute`.
        """
        meta = extract_metadata(fn)  # raises ValueError if not decorated
        self._calculations[meta.name] = fn

    # -- computation --------------------------------------------------------

    def compute(
        self,
        fn: Callable[..., Any],
        params: dict[str, Any] | None = None,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
    ) -> pd.Series:
        """Execute *fn* in-process, resolving dependencies recursively.

        Args:
            fn: A ``@calculation``-decorated function.
            params: Request-time parameter values.
            start_date: Start of the output date range (inclusive).
            end_date: End of the output date range (inclusive).

        Returns:
            The computed pandas Series, trimmed to ``[start_date, end_date]``.
        """
        params = params or {}
        meta = extract_metadata(fn)

        # 1. Resolve lookback.
        lookback_days = self._resolve_lookback(meta.lookback, meta.lookback_param, params)

        # 2. Parse dates.
        start_ts = pd.Timestamp(start_date) if start_date is not None else None
        end_ts = pd.Timestamp(end_date) if end_date is not None else None

        # 3. Expand start for lookback.
        if start_ts is not None and lookback_days > 0:
            expanded_start = start_ts - pd.tseries.offsets.BDay(lookback_days)
        else:
            expanded_start = start_ts

        # 4. Resolve dependencies (series inputs).
        series_inputs: dict[str, Any] = {}
        for arg_name, dep_meta in meta.dependencies.items():
            series_inputs[arg_name] = self._fetch_dep(
                dep_meta, params, expanded_start, end_ts
            )

        # 5. Resolve scalar Param arguments.
        kwargs = self._build_kwargs(fn, series_inputs, params)

        # 6. Invoke.
        result: pd.Series = fn(**kwargs)

        # 7. Trim output to the originally requested (non-expanded) range.
        return _slice_series(result, start_ts, end_ts)

    # -- internal -----------------------------------------------------------

    @staticmethod
    def _resolve_lookback(
        lookback: int | None,
        lookback_param: str | None,
        params: dict[str, Any],
    ) -> int:
        if lookback is not None:
            return lookback
        if lookback_param is not None:
            if lookback_param not in params:
                raise ValueError(
                    f"lookback_param '{lookback_param}' not found in params"
                )
            return int(params[lookback_param])
        return 0

    def _fetch_dep(
        self,
        dep_meta: DepMetadata,
        params: dict[str, Any],
        expanded_start: pd.Timestamp | None,
        end: pd.Timestamp | None,
    ) -> pd.Series:
        """Resolve a single dependency — from data source or another calc."""
        source = _resolve_param_value(dep_meta.source, params)
        dep_params = {
            k: _resolve_param_value(v, params) for k, v in dep_meta.params.items()
        }

        # Data source lookup.
        if source in self._data_sources:
            return _slice_series(self._data_sources[source], expanded_start, end)

        # Recursive calculation.
        if source in self._calculations:
            dep_fn = self._calculations[source]
            merged_params = {**params, **dep_params}
            return self.compute(
                dep_fn,
                params=merged_params,
                start_date=str(expanded_start) if expanded_start is not None else None,
                end_date=str(end) if end is not None else None,
            )

        raise ValueError(
            f"Unknown source '{source}'. "
            f"Register it with register_data() or register_calculation()."
        )

    @staticmethod
    def _build_kwargs(
        fn: Callable[..., Any],
        series_inputs: dict[str, Any],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Build ``**kwargs`` combining series inputs and resolved Param scalars."""
        sig = inspect.signature(fn)
        kwargs: dict[str, Any] = {}

        for arg_name, p in sig.parameters.items():
            if arg_name in series_inputs:
                kwargs[arg_name] = series_inputs[arg_name]
            elif isinstance(p.default, Param):
                param_name = p.default.name
                if param_name not in params:
                    raise ValueError(
                        f"Missing required parameter '{param_name}' "
                        f"for argument '{arg_name}'"
                    )
                kwargs[arg_name] = params[param_name]

        return kwargs
