"""Dep and Param descriptors for declaring calculation dependencies and parameters."""

from __future__ import annotations

from datetime import date
from typing import Any


class Param:
    """Placeholder resolved at request time to a named parameter value.

    Used inside ``Dep()`` declarations and as function default values to indicate
    that a value is supplied by the caller at request time.
    """

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"Param({self.name!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Param) and self.name == other.name

    def __hash__(self) -> int:
        return hash(("Param", self.name))


_VALID_ALIGN_MODES = frozenset({"inner", "ffill"})


class Dep:
    """Declares an upstream dependency on a function argument.

    ``source`` identifies the upstream calculation or core data source.  It can be
    a literal string (e.g. ``"market_data:aapl_close"``) or a ``Param()``
    for dynamic source resolution at request time.

    ``align`` controls how the engine aligns this input's dates with sibling
    inputs before invoking the calculation.  Valid values:

    - ``None`` (default) — no alignment; series arrives with its natural dates.
    - ``"inner"`` — restrict to dates common across all aligned inputs.
    - ``"ffill"`` — union of all dates, forward-fill missing values.

    Can also be a ``Param()`` for caller-specified alignment at request time.

    ``as_of`` controls vintage routing for this dependency (Step 16):

    - ``None`` (default) — inherit from the request context. If the caller
      requested ``as_of=T``, this dep sees the point-in-time view; otherwise
      it uses latest-tracking data.
    - ``"latest"`` — force latest vintage regardless of request ``as_of``.
      Creates an intentional look-ahead hole — the engine logs a warning.
    - ``date(YYYY, MM, DD)`` — pin this dep to a specific vintage date.

    Keyword arguments in ``params`` are forwarded to the upstream calculation.
    Values can be literals or ``Param()`` instances for request-time forwarding.
    """

    __slots__ = ("source", "align", "as_of", "params")

    def __init__(
        self,
        source: str | Param,
        *,
        align: str | Param | None = None,
        as_of: str | date | None = None,
        **params: Any,
    ) -> None:
        if not isinstance(source, str | Param):
            raise TypeError(
                f"Dep() source must be a str or Param, got {type(source).__name__}"
            )
        if isinstance(align, str) and align not in _VALID_ALIGN_MODES:
            raise ValueError(
                f"Dep() align must be None, 'inner', 'ffill', or Param(), got {align!r}"
            )
        if align is not None and not isinstance(align, str | Param):
            raise TypeError(
                f"Dep() align must be a str, Param, or None, got {type(align).__name__}"
            )
        if as_of is not None and not isinstance(as_of, (str, date)):
            raise TypeError(
                f"Dep() as_of must be 'latest', a date, or None, got {type(as_of).__name__}"
            )
        if isinstance(as_of, str) and as_of != "latest":
            raise ValueError(
                f"Dep() as_of string must be 'latest' (the only accepted literal); "
                f"use a datetime.date instance to pin a specific vintage. got {as_of!r}"
            )
        self.source = source
        self.align: str | Param | None = align
        self.as_of: str | date | None = as_of
        self.params: dict[str, Any] = params

    def __repr__(self) -> str:
        parts: list[str] = [repr(self.source)]
        if self.align is not None:
            parts.append(f"align={self.align!r}")
        if self.as_of is not None:
            parts.append(f"as_of={self.as_of!r}")
        parts.extend(f"{k}={v!r}" for k, v in self.params.items())
        return f"Dep({', '.join(parts)})"

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Dep)
            and self.source == other.source
            and self.align == other.align
            and self.as_of == other.as_of
            and self.params == other.params
        )

    __hash__ = None  # type: ignore[assignment]
