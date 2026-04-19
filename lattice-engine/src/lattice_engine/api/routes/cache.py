"""Cache observability + targeted invalidation endpoints (Step 15 folded in)."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from lattice_engine.api.dependencies import get_cache_store, get_core_data_registry
from lattice_engine.api.schemas import (
    CacheInvalidateRequest,
    CacheInvalidateResponse,
    CacheStatusResponse,
)
from lattice_engine.cache.store import CacheStore
from lattice_engine.core.registry import CoreDataRegistry
from lattice_engine.dag.hashing import compute_params_hash

router = APIRouter(tags=["cache"])


def _parse_params(params: str | None) -> dict[str, Any]:
    if not params:
        return {}
    try:
        parsed = json.loads(params)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_params",
                "message": f"params must be valid JSON: {exc.msg}",
            },
        ) from exc
    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_params",
                "message": "params JSON must decode to an object",
            },
        )
    return parsed


def _params_hash_for(
    calc: str, parsed_params: dict, core_data: CoreDataRegistry,
) -> str:
    """Return the params_hash convention for a ``calc_series`` lookup.

    Core data sources use hardcoded ``""`` as their hash (matches what
    :class:`DataInjectionService` and :class:`DAGResolver` write). Every
    other calc uses the deterministic SHA-256-based params hash.
    """
    if core_data.is_core_data(calc):
        return ""
    return compute_params_hash(parsed_params)


@router.get("/cache/status", response_model=CacheStatusResponse)
async def cache_status(
    calc: str = Query(..., description="Calculation name"),
    params: str | None = Query(
        None,
        description="JSON-encoded params dict; omit for empty params",
    ),
    as_of: date | None = Query(
        None,
        description="PIT snapshot date; omit for latest-tracking series",
    ),
    cache: CacheStore = Depends(get_cache_store),
    core_data: CoreDataRegistry = Depends(get_core_data_registry),
) -> CacheStatusResponse:
    """Return coverage info for a cached series.

    Reports the series' ``[cached_from, cached_to]`` date range and the
    total number of cached points. Also marks PIT (``as_of``) series as
    ``immutable``.
    """
    parsed_params = _parse_params(params)
    params_hash = _params_hash_for(calc, parsed_params, core_data)
    status = await cache.get_status(calc, params_hash, as_of=as_of)

    if status is None:
        return CacheStatusResponse(
            cached=False,
            calc=calc,
            params=parsed_params,
            as_of=str(as_of) if as_of else None,
            immutable=as_of is not None,
            coverage=None,
        )

    coverage = {
        "min_date": str(status["cached_from"]) if status["cached_from"] else None,
        "max_date": str(status["cached_to"]) if status["cached_to"] else None,
        "data_points": status["data_points"],
        "last_updated": status["last_updated"].isoformat(),
        "calc_pack": status["calc_pack"],
    }
    return CacheStatusResponse(
        cached=True,
        calc=calc,
        params=parsed_params,
        as_of=str(as_of) if as_of else None,
        immutable=as_of is not None,
        coverage=coverage,
    )


@router.post("/cache/invalidate", response_model=CacheInvalidateResponse)
async def cache_invalidate(
    request: CacheInvalidateRequest,
    cache: CacheStore = Depends(get_cache_store),
    core_data: CoreDataRegistry = Depends(get_core_data_registry),
) -> CacheInvalidateResponse:
    """Targeted cache invalidation — deletes rows for a specific series.

    No cascade. Downstream calcs that consumed this data will detect
    staleness on their next read via the L4b watermark+revision-log
    mechanism (provided the upstream revision was recorded via
    ``POST /data/inject`` with a ``knowledge_date``).
    """
    params_hash = _params_hash_for(request.calc, request.params, core_data)
    series_id = await cache.get_series_id(
        request.calc, params_hash, as_of=request.as_of,
    )
    if series_id is None:
        return CacheInvalidateResponse(status="ok", deleted_points=0)

    if request.start_date is not None and request.end_date is not None:
        deleted = await cache.delete_range(
            series_id, request.start_date, request.end_date,
        )
    else:
        deleted = await cache.delete_all(series_id)

    return CacheInvalidateResponse(status="ok", deleted_points=deleted)
