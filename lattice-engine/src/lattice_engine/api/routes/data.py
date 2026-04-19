"""Data injection and status endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from lattice_engine.api.dependencies import get_injection_service
from lattice_engine.api.schemas import (
    DataStatusResponse,
    InjectBatchRequest,
    InjectBatchResponse,
    InjectRequest,
    InjectResponse,
)
from lattice_engine.core.errors import InvalidSourceError
from lattice_engine.core.injection import BatchValidationError, DataInjectionService, InjectionPoint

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
) -> DataStatusResponse:
    return await service.get_status(source)
