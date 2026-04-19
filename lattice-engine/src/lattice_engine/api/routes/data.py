"""Data injection and status endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query

from lattice_engine.api.dependencies import (
    get_injection_service,
    get_release_service,
)
from lattice_engine.api.schemas import (
    DataStatusResponse,
    InjectBatchRequest,
    InjectBatchResponse,
    InjectRequest,
    InjectResponse,
)
from lattice_engine.core.errors import InvalidSourceError
from lattice_engine.core.injection import BatchValidationError, DataInjectionService, InjectionPoint
from lattice_engine.releases.service import ReleaseCalendarService, ReleaseStatus

router = APIRouter(tags=["data"])


@router.post("/data/inject", response_model=InjectResponse)
async def inject_data(
    request: InjectRequest,
    service: DataInjectionService = Depends(get_injection_service),
) -> InjectResponse:
    try:
        if request.type == "eod":
            await service.inject_eod(
                request.source,
                request.date,
                request.value,
                knowledge_date=request.knowledge_date,
            )
        else:
            await service.inject_live(request.source, request.date, request.value)
    except InvalidSourceError as exc:
        raise HTTPException(status_code=400, detail={"error": "invalid_source", "message": str(exc)})

    return InjectResponse(
        status="ok",
        source=request.source,
        date=request.date.isoformat(),
        type=request.type,
    )


@router.post("/data/inject/batch", response_model=InjectBatchResponse)
async def inject_batch(
    request: InjectBatchRequest,
    service: DataInjectionService = Depends(get_injection_service),
) -> InjectBatchResponse:
    points = [
        InjectionPoint(
            source=p.source,
            date=p.date,
            value=p.value,
            type=p.type,
            knowledge_date=p.knowledge_date,
        )
        for p in request.points
    ]
    try:
        count = await service.inject_batch(points)
    except BatchValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "batch_validation_failed", "errors": exc.errors},
        )

    return InjectBatchResponse(status="ok", count=count)


@router.get("/data/status", response_model=DataStatusResponse)
async def data_status(
    source: str | None = Query(None, description="Filter by source name"),
    service: DataInjectionService = Depends(get_injection_service),
    release_service: ReleaseCalendarService | None = Depends(get_release_service),
) -> DataStatusResponse:
    """Return per-source status enriched with release-calendar context.

    When a release calendar service is wired, each source carries
    ``next_expected_release`` (earliest future slot),
    ``latest_actual_release`` (most recent actual publish), and
    ``days_since_last_release``.  Deployments without the release service
    return the pre-Step-18 shape.
    """
    status = await service.get_status(source)
    if release_service is None:
        return status

    now = datetime.now(timezone.utc)
    await release_service.evaluate(source=source, now=now)

    for src_status in status.sources:
        slots = await release_service.list_slots(
            source=src_status.source, now=now,
        )
        actuals = [
            row for row, _ in slots if row.actual_release_ts is not None
        ]
        upcoming = [
            row
            for row, st in slots
            if st is ReleaseStatus.NOT_YET_DUE
        ]
        if upcoming:
            src_status.next_expected_release = (
                upcoming[0].expected_release_ts.isoformat()
            )
        if actuals:
            latest = max(actuals, key=lambda r: r.actual_release_ts)
            src_status.latest_actual_release = latest.actual_release_ts.isoformat()
            src_status.days_since_last_release = (
                now - latest.actual_release_ts
            ).days
    return status
