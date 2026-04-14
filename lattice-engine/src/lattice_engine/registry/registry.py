"""Function Registry — engine-side catalog of all registered calculations.

The registry is populated at startup from ``calc_manifest.yaml`` files.  It
never imports calc pack Python code.  Three tiers of validation ensure
errors surface as early as possible:

1. **Parse time** — structural correctness of a single manifest (handled by
   :func:`~lattice_engine.registry.manifest.parse_manifest`).
2. **Load time** — name collisions across packs, manifest/config name match
   (handled by :meth:`FunctionRegistry.load_calc_pack`).
3. **Validate time** — cross-pack dependency target resolution (handled by
   :meth:`FunctionRegistry.validate`).
"""

from __future__ import annotations

from pathlib import Path

from lattice_engine.registry.manifest import parse_manifest
from lattice_engine.registry.models import (
    CalcPackInfo,
    CalculationEntry,
    ParamRef,
)


class RegistryError(Exception):
    """Raised when registry loading or validation fails."""


class FunctionRegistry:
    """In-memory registry of all known calculations."""

    def __init__(self) -> None:
        self._entries: dict[str, CalculationEntry] = {}
        self._calc_packs: dict[str, CalcPackInfo] = {}

    def load_calc_pack(self, manifest_path: Path, calc_pack_name: str) -> None:
        """Parse a manifest and register all its calculations.

        Raises:
            RegistryError: If the manifest's ``calc_pack.name`` does not match
                *calc_pack_name*, or if any calculation name collides with an
                already-registered name from another pack.
        """
        pack_info, entries = parse_manifest(Path(manifest_path))

        if pack_info.name != calc_pack_name:
            raise RegistryError(
                f"Manifest at {manifest_path} declares calc_pack.name='{pack_info.name}' "
                f"but engine config expects '{calc_pack_name}'"
            )

        for entry in entries:
            if entry.name in self._entries:
                existing = self._entries[entry.name]
                raise RegistryError(
                    f"Duplicate calculation name '{entry.name}': declared in both "
                    f"'{existing.calc_pack}' and '{calc_pack_name}'"
                )
            self._entries[entry.name] = entry

        self._calc_packs[calc_pack_name] = pack_info

    def get(self, name: str) -> CalculationEntry | None:
        """Look up a calculation by name."""
        return self._entries.get(name)

    def list_all(self) -> list[CalculationEntry]:
        """Return all registered calculations."""
        return list(self._entries.values())

    def get_by_calc_pack(self, calc_pack: str) -> list[CalculationEntry]:
        """Return all calculations belonging to a calc pack."""
        return [e for e in self._entries.values() if e.calc_pack == calc_pack]

    def get_calc_pack_info(self, calc_pack: str) -> CalcPackInfo | None:
        """Return metadata for a calc pack (needed by Worker Manager)."""
        return self._calc_packs.get(calc_pack)

    def list_calc_packs(self) -> list[str]:
        """Return names of all loaded calc packs."""
        return list(self._calc_packs.keys())

    def validate(self) -> None:
        """Run cross-pack validation.

        Checks that every static (non-``ParamRef``) dependency source either:
        - References a calculation that exists in the registry, **or**
        - Contains a ``:`` character (core data source convention).

        Raises:
            RegistryError: With a description of all validation failures.
        """
        errors: list[str] = []

        for entry in self._entries.values():
            for arg_name, dep in entry.dependencies.items():
                if isinstance(dep.source, ParamRef):
                    continue  # dynamic — resolved at request time

                source: str = dep.source
                if ":" in source:
                    continue  # core data source (e.g. "market_data:aapl_close")

                if source not in self._entries:
                    errors.append(
                        f"Calculation '{entry.name}' (pack '{entry.calc_pack}'): "
                        f"dependency '{arg_name}' references unknown source '{source}' "
                        f"(not a registered calculation and does not match core data "
                        f"source convention 'namespace:identifier')"
                    )

        if errors:
            raise RegistryError(
                f"Registry validation failed with {len(errors)} error(s):\n"
                + "\n".join(f"  - {e}" for e in errors)
            )
