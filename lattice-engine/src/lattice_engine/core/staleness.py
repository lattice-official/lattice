"""Staleness configuration for live data sources."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta


_VALID_ON_STALE = frozenset({"error", "warn_and_use_eod"})


@dataclass(frozen=True)
class StalenessConfig:
    """Staleness threshold for a single core data source."""

    max_age: timedelta
    on_stale: str  # "error" | "warn_and_use_eod"

    def __post_init__(self) -> None:
        if self.on_stale not in _VALID_ON_STALE:
            raise ValueError(
                f"on_stale must be one of {sorted(_VALID_ON_STALE)}, "
                f"got '{self.on_stale}'"
            )


class StalenessManager:
    """Resolves staleness configuration per core data source.

    Each source may have its own threshold; unmatched sources fall
    back to the default.
    """

    def __init__(
        self,
        default: StalenessConfig,
        overrides: dict[str, StalenessConfig] | None = None,
    ) -> None:
        self._default = default
        self._overrides: dict[str, StalenessConfig] = overrides or {}

    @property
    def default(self) -> StalenessConfig:
        return self._default

    def get_config(self, source: str) -> StalenessConfig:
        """Return the staleness config for *source*, or the default."""
        return self._overrides.get(source, self._default)
