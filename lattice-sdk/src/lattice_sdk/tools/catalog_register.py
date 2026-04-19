"""Convenience helpers for registering derived catalog entries.

The Lattice catalog (Step 17) lets researchers discover series by
dimensional tags like ``country=US&concept=CPI.YOY`` instead of
calc-pack-specific names. For transforms from ``lattice-macro-transforms``
(Step 19) the common pattern is:

1. Operator has a raw source, e.g. ``macro:us_cpi_hl``.
2. They register a derived binding like ``yoy(source=macro:us_cpi_hl)``
   under the canonical symbol ``US.CPI.YOY`` with ``concept='CPI.YOY'``.
3. Researchers later find it by concept, regardless of which calc pack
   produces it.

This module provides:

- :func:`build_derived_entry` — pure-Python payload builder (no HTTP dep).
- CLI: ``python -m lattice_sdk.tools.catalog_register <endpoint> ...``
  (stdlib ``urllib``; no runtime dep).
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
from typing import Any


def build_derived_entry(
    *,
    symbol: str,
    calc: str,
    params: dict[str, Any],
    concept: str | None = None,
    country: str | None = None,
    frequency: str | None = None,
    unit: str | None = None,
    canonical: bool = False,
    tags: dict[str, Any] | None = None,
    description: str | None = None,
    batch_enabled: bool = False,
    batch_history_depth: int | None = None,
    batch_history_start: str | None = None,
    batch_schedule_cron: str | None = None,
) -> dict[str, Any]:
    """Build a ``CatalogEntryCreate`` payload for a derived calc binding.

    The shape matches the engine's ``POST /catalog/entries`` request schema.
    Pass the returned dict to whichever HTTP client you already use, or hand
    it to the ``catalog_register`` CLI which POSTs it via stdlib urllib.

    Only ``symbol``, ``calc``, and ``params`` are strictly required. The
    dimensional fields (``concept``, ``country``, ``frequency``, ``unit``)
    power search; ``canonical=True`` marks this as the single authoritative
    binding for the ``(country, concept, frequency)`` triple.
    """
    payload: dict[str, Any] = {
        "symbol": symbol,
        "kind": "derived",
        "calc": calc,
        "params": params,
        "canonical": canonical,
        "batch_enabled": batch_enabled,
    }
    if concept is not None:
        payload["concept"] = concept
    if country is not None:
        payload["country"] = country
    if frequency is not None:
        payload["frequency"] = frequency
    if unit is not None:
        payload["unit"] = unit
    if tags is not None:
        payload["tags"] = tags
    if description is not None:
        payload["description"] = description
    if batch_history_depth is not None:
        payload["batch_history_depth"] = batch_history_depth
    if batch_history_start is not None:
        payload["batch_history_start"] = batch_history_start
    if batch_schedule_cron is not None:
        payload["batch_schedule_cron"] = batch_schedule_cron
    return payload


def post_entry(endpoint: str, payload: dict[str, Any], *, timeout: float = 15.0) -> dict[str, Any]:
    """POST *payload* to ``<endpoint>/catalog/entries`` via stdlib urllib.

    Returns the parsed JSON response. Raises
    :class:`urllib.error.HTTPError` on 4xx/5xx.
    """
    url = endpoint.rstrip("/") + "/catalog/entries"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def _parse_params(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--params must be a JSON object, got invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SystemExit(f"--params must be a JSON object, got {type(parsed).__name__}")
    return parsed


def main(argv: list[str] | None = None) -> None:
    """CLI: register a derived catalog entry by POSTing to a running engine."""
    parser = argparse.ArgumentParser(
        prog="lattice_sdk.tools.catalog_register",
        description="Register a derived catalog entry via POST /catalog/entries.",
    )
    parser.add_argument("endpoint", help="Engine base URL, e.g. http://localhost:8000")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--calc", required=True, help="Calculation name, e.g. yoy")
    parser.add_argument(
        "--params",
        required=True,
        help='JSON object of params, e.g. \'{"source": "macro:us_cpi_hl", "mode": "pct"}\'',
    )
    parser.add_argument("--concept", default=None)
    parser.add_argument("--country", default=None)
    parser.add_argument("--frequency", default=None)
    parser.add_argument("--unit", default=None)
    parser.add_argument("--canonical", action="store_true")
    parser.add_argument("--description", default=None)

    args = parser.parse_args(argv)

    payload = build_derived_entry(
        symbol=args.symbol,
        calc=args.calc,
        params=_parse_params(args.params),
        concept=args.concept,
        country=args.country,
        frequency=args.frequency,
        unit=args.unit,
        canonical=args.canonical,
        description=args.description,
    )

    try:
        result = post_entry(args.endpoint, payload)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP {exc.code} {exc.reason}\n{body}", file=sys.stderr)
        sys.exit(1)
    except urllib.error.URLError as exc:
        print(f"Connection error: {exc.reason}", file=sys.stderr)
        sys.exit(1)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
