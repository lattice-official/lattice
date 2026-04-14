"""GET /health endpoint with DB and worker checks."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from sqlalchemy import text

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check(request: Request) -> dict[str, Any]:
    # Database check
    db_status = "ok"
    try:
        session_factory = request.app.state.session_factory
        async with session_factory() as session:
            await session.execute(text("SELECT 1"))
    except Exception as e:
        db_status = str(e)

    # Worker check
    manager = request.app.state.worker_manager
    status = manager.get_status()
    total_pools = len(status.pools)
    healthy_pools = sum(
        1
        for pool in status.pools
        if any(w.state in ("ready", "busy") for w in pool.workers)
    )

    # Determine overall status
    db_ok = db_status == "ok"
    workers_ok = total_pools > 0 and healthy_pools == total_pools

    if db_ok and workers_ok:
        overall = "healthy"
    elif db_ok:
        overall = "degraded"
    else:
        overall = "unhealthy"

    return {
        "status": overall,
        "database": db_status,
        "workers": {
            "total_pools": total_pools,
            "healthy_pools": healthy_pools,
        },
    }
