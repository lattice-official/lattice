"""Deterministic parameter hashing for cache keys and node deduplication."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def _normalize(value: Any) -> Any:
    """Recursively normalize a value for canonical serialization.

    - Dicts: sort keys, recurse into values.
    - Lists: recurse into elements.
    - Scalars: pass through (int, float, str, bool, None).
    """
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    return value


def compute_params_hash(params: dict[str, Any]) -> str:
    """Deterministic hash of a parameter dictionary.

    Produces the same hash regardless of key insertion order.
    Handles nested dicts (e.g. nested calc references) as structured
    values.  SHA-256 of canonical JSON, truncated to 16 hex chars.
    """
    normalized = _normalize(params)
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return digest[:16]
