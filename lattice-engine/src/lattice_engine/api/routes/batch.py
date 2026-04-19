"""Batch endpoints — manifest view + manual trigger.

The platform ships **no** in-process scheduler in v1. An external
orchestrator (Airflow, Autosys, cron) calls ``POST /batch/trigger`` on
the configured cadence. ``GET /manifest`` returns the catalog-driven
batch population so operators and external schedulers can discover what
should be running and when each entry last ran.
"""

from __future__ import annotations

import datetime
from typing import Any
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Body, Depends, HTTPException, Request, status

from lattice_engine.api.dependencies import (
    get_batch_runner,
    get_catalog_service,
    get_market_timezone,
)
from lattice_engine.batch.runner import BatchRunner
from lattice_engine.catalog.errors import CatalogEntryNotFoundError
from lattice_engine.catalog.service import CatalogService

router = APIRouter(tags=["batch"])


@router.get("/manifest")
async def get_manifest(
    catalog: CatalogService = Depends(get_catalog_service),
    market_tz: ZoneInfo = Depends(get_market_timezone),
) -> dict[str, Any]:
    """List all batch-enabled catalog entries plus their last-run state."""
    entries = await catalog.list_batch_enabled()
    return {
        "engine_now": datetime.datetime.now(market_tz).isoformat(),
        "market_timezone": str(market_tz),
        "entries": [
            {
                "id": str(e.id),
                "symbol": e.symbol,
                "calc": e.calc,
                "params": e.params,
                "batch_history_depth": e.batch_history_depth,
                "batch_history_start": (
                    e.batch_history_start.isoformat()
                    if e.batch_history_start else None
                ),
                "batch_schedule_cron": e.batch_schedule_cron,
                "last_batch_run_at": (
                    e.last_batch_run_at.isoformat()
                    if e.last_batch_run_at else None
                ),
                "last_batch_run_status": e.last_batch_run_status,
                "last_batch_run_error": e.last_batch_run_error,
            }
            for e in entries
        ],
    }


@router.post("/batch/trigger")
async def trigger_batch(
    body: dict[str, Any] = Body(default_factory=dict),
    runner: BatchRunner = Depends(get_batch_runner),
) -> dict[str, Any]:
    """Manually trigger a batch run.

    Body is one of:
    * ``{}`` — run every batch-enabled entry.
    * ``{"symbol": "..."}`` — run that one entry (must be batch-enabled).
    * ``{"calc": "...", "params": {...}}`` — run all batch-enabled
      entries matching the calc (and optional exact params).
    """
    symbol = body.get("symbol")
    calc = body.get("calc")
    params = body.get("params")

    if symbol and calc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "invalid_trigger",
                "message": "specify symbol OR calc, not both",
            },
        )

    try:
        if symbol:
            report = await runner.run_by_symbol(symbol)
        elif calc:
            report = await runner.run_by_calc(calc, params)
        else:
            report = await runner.run_all()
    except CatalogEntryNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "catalog_entry_not_found", "message": str(exc)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "invalid_trigger", "message": str(exc)},
        ) from exc

    return {"status": "completed", "report": report.to_dict()}
