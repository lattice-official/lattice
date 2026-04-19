"""Dep and Param descriptors for declaring calculation dependencies and parameters."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Literal


Frequency = Literal["D", "W", "M", "Q", "A"]
"""Supported series frequencies.

- ``D`` — daily (business day by default; calendar governed per-source)
- ``W`` — weekly (Friday anchor by default)
- ``M`` — monthly (month-end anchor)
- ``Q`` — quarterly (quarter-end anchor)
- ``A`` — annual (year-end anchor)

Half-year (H1/H2) and intraday frequencies are deliberately deferred.
"""

_VALID_FREQUENCIES = frozenset({"D", "W", "M", "Q", "A"})

LookbackUnit = Literal["bd", "obs", "cal", "months"]
"""Units a lookback can be expressed in.

- ``bd`` — business days on the producer's calendar (default).
- ``obs`` — observations on the producer's frequency grid (e.g. 12 month-ends).
- ``cal`` — calendar days, no snap.
- ``months`` — months via relativedelta, then snap forward to next producer anchor.
"""

_VALID_LOOKBACK_UNITS = frozenset({"bd", "obs", "cal", "months"})


@dataclass(frozen=True)
class Lookback:
    """Structured lookback declaration: ``n`` units of ``unit``.

    A bare ``int`` is accepted anywhere a ``Lookback`` is expected and is
    coerced to ``Lookback(n, "bd")`` — preserving the pre-frequency default
    that lookback was measured in business days.
    """

    n: int
    unit: LookbackUnit = "bd"

    def __post_init__(self) -> None:
        if self.n < 0:
            raise ValueError(f"Lookback.n must be non-negative, got {self.n}")
        if self.unit not in _VALID_LOOKBACK_UNITS:
            raise ValueError(
                f"Lookback.unit must be one of {sorted(_VALID_LOOKBACK_UNITS)}, "
                f"got {self.unit!r}"
            )

    @classmethod
    def coerce(cls, value: int | "Lookback" | None) -> "Lookback | None":
        """Accept an int (interpreted as business days) or a Lookback instance.

        Returns ``None`` if *value* is ``None`` so callers can pass through
        missing/optional lookbacks unchanged.
        """
        if value is None:
            return None
        if isinstance(value, Lookback):
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return cls(value, "bd")
        raise TypeError(
            f"lookback must be int, Lookback, or None; got {type(value).__name__}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {"n": self.n, "unit": self.unit}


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


_VALID_ALIGN_MODES = frozenset({"inner", "asof", "upsample:ffill", "downsample:last"})


class Dep:
    """Declares an upstream dependency on a function argument.

    ``source`` identifies the upstream calculation or core data source.  It can be
    a literal string (e.g. ``"market_data:aapl_close"``) or a ``Param()``
    for dynamic source resolution at request time.

    ``frequency`` optionally declares the expected input frequency (``"D"``,
    ``"W"``, ``"M"``, ``"Q"``, ``"A"``).  When omitted the engine inherits the
    producer's declared frequency.  A mismatch between the declared and
    inherited frequency raises at request time.

    ``align`` controls how the engine aligns this input's dates with sibling
    inputs before invoking the calculation.  Valid values:

    - ``None`` (default) — inner join when all inputs share a frequency;
      raises at request time if any pair mismatches with no declared mode.
    - ``"inner"`` — restrict to dates common across all aligned inputs.
    - ``"asof"`` — backward-fill producer onto the consumer's index
      (``pd.merge_asof`` semantics).  Natural choice for consuming a
      lower-frequency source from a higher-frequency calc.
    - ``"upsample:ffill"`` — reindex producer onto consumer's higher-freq
      calendar with forward-fill.
    - ``"downsample:last"`` — resample producer to consumer's lower freq
      taking the last observation of each period.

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

    __slots__ = ("source", "frequency", "align", "as_of", "params")

    def __init__(
        self,
        source: str | Param,
        *,
        frequency: Frequency | None = None,
        align: str | Param | None = None,
        as_of: str | date | None = None,
        **params: Any,
    ) -> None:
        if not isinstance(source, str | Param):
            raise TypeError(
                f"Dep() source must be a str or Param, got {type(source).__name__}"
            )
        if frequency is not None and frequency not in _VALID_FREQUENCIES:
            raise ValueError(
                f"Dep() frequency must be one of {sorted(_VALID_FREQUENCIES)} "
                f"or None, got {frequency!r}"
            )
        if isinstance(align, str) and align not in _VALID_ALIGN_MODES:
            raise ValueError(
                f"Dep() align must be None, one of {sorted(_VALID_ALIGN_MODES)}, "
                f"or Param(), got {align!r}"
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
        self.frequency: Frequency | None = frequency
        self.align: str | Param | None = align
        self.as_of: str | date | None = as_of
        self.params: dict[str, Any] = params

    def __repr__(self) -> str:
        parts: list[str] = [repr(self.source)]
        if self.frequency is not None:
            parts.append(f"frequency={self.frequency!r}")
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
            and self.frequency == other.frequency
            and self.align == other.align
            and self.as_of == other.as_of
            and self.params == other.params
        )

    __hash__ = None  # type: ignore[assignment]
