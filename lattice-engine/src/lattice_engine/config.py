"""Engine configuration.

Simple scalar settings (database URL, log level) are loaded from environment
variables via ``pydantic_settings``.  Calc pack configurations are loaded from
the YAML config file because they are complex nested structures that do not
map well to environment variables.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

if TYPE_CHECKING:
    from lattice_engine.core.staleness import StalenessManager

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

_VALID_RESTART_POLICIES = frozenset({"always", "on_failure", "never"})
_VALID_PROVIDER_TYPES = frozenset({"csv", "builtin_vintage"})
_VALID_ON_STALE = frozenset({"error", "warn_and_use_eod"})


class LatticeConfig(BaseSettings):
    """Scalar engine settings, overridable via ``LATTICE_*`` env vars."""

    model_config = SettingsConfigDict(env_prefix="LATTICE_")

    database_url: str = "postgresql+asyncpg://lattice:lattice@localhost:5432/lattice"
    log_level: str = "INFO"
    config_path: str = "lattice_config.yaml"


@dataclass(frozen=True)
class CalcPackConfig:
    """Configuration for a single calc pack (from YAML)."""

    name: str
    path: str  # filesystem path to calc pack root
    python: str  # interpreter path
    max_workers: int = 1
    restart_policy: str = "always"  # "always" | "on_failure" | "never"


@dataclass(frozen=True)
class CoreDataProviderConfig:
    """Configuration for a single core data provider (from YAML)."""

    type: str  # "csv", future: "bloomberg", etc.
    prefix: str  # namespace prefix (e.g. "market_data")
    params: dict[str, Any]  # provider-specific kwargs (e.g. data_dir)
    calendar: str | None = None  # named business-day calendar (None = default)
    frequency: str | None = None  # declared source frequency (None = D)
    release_rule: str | None = None  # e.g. "15bd_after_period_end"
    grace_period_bd: int | None = None  # staleness grace (bd), per-source default


def load_calc_pack_configs(config_path: Path | str) -> list[CalcPackConfig]:
    """Load the ``calc_packs`` list from the YAML config file.

    Returns an empty list if ``calc_packs`` is missing or empty.

    Raises:
        FileNotFoundError: If *config_path* does not exist.
        ValueError: If entries are malformed.
    """
    config_path = Path(config_path)
    raw = yaml.safe_load(config_path.read_text())

    if not isinstance(raw, dict):
        raise ValueError(f"{config_path}: config file must be a YAML mapping")

    raw_packs = raw.get("calc_packs")
    if not raw_packs:
        return []

    if not isinstance(raw_packs, list):
        raise ValueError(f"{config_path}: 'calc_packs' must be a list")

    configs: list[CalcPackConfig] = []
    for idx, entry in enumerate(raw_packs):
        configs.append(_parse_calc_pack_entry(config_path, entry, idx))
    return configs


def _parse_calc_pack_entry(
    config_path: Path, raw: Any, idx: int
) -> CalcPackConfig:
    prefix = f"calc_packs[{idx}]"

    if not isinstance(raw, dict):
        raise ValueError(f"{config_path}: {prefix} must be a mapping")

    name = _require_str(config_path, raw, "name", prefix)
    path = _require_str(config_path, raw, "path", prefix)
    python = _require_str(config_path, raw, "python", prefix)

    max_workers = raw.get("max_workers", 1)
    if not isinstance(max_workers, int) or isinstance(max_workers, bool) or max_workers < 1:
        raise ValueError(
            f"{config_path}: {prefix}.max_workers must be a positive integer, got {max_workers!r}"
        )

    restart_policy = raw.get("restart_policy", "always")
    if restart_policy not in _VALID_RESTART_POLICIES:
        raise ValueError(
            f"{config_path}: {prefix}.restart_policy must be one of "
            f"{sorted(_VALID_RESTART_POLICIES)}, got '{restart_policy}'"
        )

    return CalcPackConfig(
        name=name,
        path=path,
        python=python,
        max_workers=max_workers,
        restart_policy=restart_policy,
    )


def load_core_data_configs(config_path: Path | str) -> list[CoreDataProviderConfig]:
    """Load the ``core_data.providers`` list from the YAML config file.

    Relative paths inside ``params`` (e.g. ``data_dir``) are resolved
    relative to the config file's parent directory.

    Returns an empty list if ``core_data`` or ``core_data.providers`` is
    missing or empty.

    Raises:
        FileNotFoundError: If *config_path* does not exist.
        ValueError: If entries are malformed.
    """
    config_path = Path(config_path)
    raw = yaml.safe_load(config_path.read_text())

    if not isinstance(raw, dict):
        raise ValueError(f"{config_path}: config file must be a YAML mapping")

    core_data = raw.get("core_data")
    if not core_data:
        return []

    if not isinstance(core_data, dict):
        raise ValueError(f"{config_path}: 'core_data' must be a mapping")

    raw_providers = core_data.get("providers")
    if not raw_providers:
        return []

    if not isinstance(raw_providers, list):
        raise ValueError(f"{config_path}: 'core_data.providers' must be a list")

    base_path = config_path.parent
    configs: list[CoreDataProviderConfig] = []
    for idx, entry in enumerate(raw_providers):
        configs.append(_parse_provider_entry(config_path, entry, idx, base_path))
    return configs


def _parse_provider_entry(
    config_path: Path, raw: Any, idx: int, base_path: Path
) -> CoreDataProviderConfig:
    prefix_label = f"core_data.providers[{idx}]"

    if not isinstance(raw, dict):
        raise ValueError(f"{config_path}: {prefix_label} must be a mapping")

    ptype = _require_str(config_path, raw, "type", prefix_label)
    if ptype not in _VALID_PROVIDER_TYPES:
        raise ValueError(
            f"{config_path}: {prefix_label}.type must be one of "
            f"{sorted(_VALID_PROVIDER_TYPES)}, got '{ptype}'"
        )

    prefix = _require_str(config_path, raw, "prefix", prefix_label)

    params = raw.get("params", {})
    if not isinstance(params, dict):
        raise ValueError(
            f"{config_path}: {prefix_label}.params must be a mapping"
        )

    # Resolve relative paths in params
    resolved_params = dict(params)
    if "data_dir" in resolved_params:
        resolved_params["data_dir"] = str(
            (base_path / resolved_params["data_dir"]).resolve()
        )

    calendar = raw.get("calendar")
    if calendar is not None and not isinstance(calendar, str):
        raise ValueError(
            f"{config_path}: {prefix_label}.calendar must be a string"
        )

    frequency = raw.get("frequency")
    if frequency is not None and frequency not in {"D", "W", "M", "Q", "A"}:
        raise ValueError(
            f"{config_path}: {prefix_label}.frequency must be one of "
            f"D/W/M/Q/A, got {frequency!r}"
        )

    release_rule = raw.get("release_rule")
    if release_rule is not None and not isinstance(release_rule, str):
        raise ValueError(
            f"{config_path}: {prefix_label}.release_rule must be a string"
        )

    grace_period_bd = raw.get("grace_period_bd")
    if grace_period_bd is not None:
        if (
            not isinstance(grace_period_bd, int)
            or isinstance(grace_period_bd, bool)
            or grace_period_bd < 0
        ):
            raise ValueError(
                f"{config_path}: {prefix_label}.grace_period_bd must be a "
                f"non-negative integer, got {grace_period_bd!r}"
            )

    return CoreDataProviderConfig(
        type=ptype,
        prefix=prefix,
        params=resolved_params,
        calendar=calendar,
        frequency=frequency,
        release_rule=release_rule,
        grace_period_bd=grace_period_bd,
    )


def _require_str(config_path: Path, mapping: dict[str, Any], key: str, prefix: str) -> str:
    value = mapping.get(key)
    if value is None:
        raise ValueError(f"{config_path}: missing required field '{prefix}.{key}'")
    if not isinstance(value, str):
        raise ValueError(
            f"{config_path}: '{prefix}.{key}' must be a string, got {type(value).__name__}"
        )
    return value


# ------------------------------------------------------------------
# Live data configuration
# ------------------------------------------------------------------

@dataclass(frozen=True)
class LiveDataConfig:
    """Parsed live data configuration."""

    market_timezone: ZoneInfo
    staleness_manager: StalenessManager


_DEFAULT_MARKET_TIMEZONE = "America/New_York"
_DEFAULT_MAX_AGE_SECONDS = 600
_DEFAULT_ON_STALE = "warn_and_use_eod"


def load_live_data_config(config_path: Path | str) -> LiveDataConfig:
    """Load the ``live_data`` section from the YAML config file.

    Returns sensible defaults when the section is absent.
    """
    # Import here to avoid circular import:
    # config -> core.staleness -> core.__init__ -> core.factory -> config
    from lattice_engine.core.staleness import StalenessConfig, StalenessManager

    config_path = Path(config_path)
    raw = yaml.safe_load(config_path.read_text())

    if not isinstance(raw, dict):
        raise ValueError(f"{config_path}: config file must be a YAML mapping")

    live_data = raw.get("live_data", {})
    if not isinstance(live_data, dict):
        raise ValueError(f"{config_path}: 'live_data' must be a mapping")

    # Market timezone
    tz_name = live_data.get("market_timezone", _DEFAULT_MARKET_TIMEZONE)
    if not isinstance(tz_name, str):
        raise ValueError(
            f"{config_path}: 'live_data.market_timezone' must be a string"
        )
    try:
        market_tz = ZoneInfo(tz_name)
    except (KeyError, Exception) as exc:
        raise ValueError(
            f"{config_path}: invalid timezone '{tz_name}'"
        ) from exc

    # Staleness
    staleness_raw = live_data.get("staleness", {})
    if not isinstance(staleness_raw, dict):
        raise ValueError(f"{config_path}: 'live_data.staleness' must be a mapping")

    default_raw = staleness_raw.get("default", {})
    default_config = _parse_staleness_entry(
        config_path, default_raw, "live_data.staleness.default",
    )

    overrides: dict[str, StalenessConfig] = {}
    overrides_raw = staleness_raw.get("overrides", {})
    if not isinstance(overrides_raw, dict):
        raise ValueError(
            f"{config_path}: 'live_data.staleness.overrides' must be a mapping"
        )
    for source, entry in overrides_raw.items():
        overrides[source] = _parse_staleness_entry(
            config_path, entry, f"live_data.staleness.overrides.{source}",
        )

    staleness_manager = StalenessManager(default=default_config, overrides=overrides)

    return LiveDataConfig(
        market_timezone=market_tz,
        staleness_manager=staleness_manager,
    )


def _parse_staleness_entry(
    config_path: Path, raw: Any, prefix: str,
):
    from lattice_engine.core.staleness import StalenessConfig

    if not isinstance(raw, dict):
        raw = {}

    max_age_s = raw.get("max_age", _DEFAULT_MAX_AGE_SECONDS)
    if not isinstance(max_age_s, (int, float)) or isinstance(max_age_s, bool):
        raise ValueError(
            f"{config_path}: {prefix}.max_age must be a number, got {max_age_s!r}"
        )
    if max_age_s <= 0:
        raise ValueError(
            f"{config_path}: {prefix}.max_age must be positive, got {max_age_s}"
        )

    on_stale = raw.get("on_stale", _DEFAULT_ON_STALE)
    if on_stale not in _VALID_ON_STALE:
        raise ValueError(
            f"{config_path}: {prefix}.on_stale must be one of "
            f"{sorted(_VALID_ON_STALE)}, got '{on_stale}'"
        )

    return StalenessConfig(
        max_age=timedelta(seconds=max_age_s),
        on_stale=on_stale,
    )
