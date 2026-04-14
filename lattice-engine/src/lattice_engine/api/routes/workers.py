"""GET /workers/status and POST /workers/restart endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from lattice_engine.api.dependencies import get_worker_manager
from lattice_engine.api.schemas import WorkerRestartRequest
from lattice_engine.workers.manager import WorkerManager

router = APIRouter(tags=["workers"])


@router.get("/workers/status")
async def workers_status(
    manager: WorkerManager = Depends(get_worker_manager),
) -> dict[str, Any]:
    return manager.get_status().to_dict()


@router.post("/workers/restart")
async def restart_workers(
    request: WorkerRestartRequest,
    manager: WorkerManager = Depends(get_worker_manager),
) -> dict[str, str]:
    try:
        await manager.restart_pack(request.calc_pack)
    except ValueError as e:
        raise HTTPException(
            status_code=404,
            detail={"error": "unknown_calc_pack", "message": str(e)},
        ) from e
    return {"status": "restarted", "calc_pack": request.calc_pack}
