"""Catalog CRUD endpoints (Step 14 minimal surface).

Step 17 will extend this router with dimensional search, ``/data/query``,
and ``/catalog/symbols/{sym}/lineage`` on top of the same service.
"""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from lattice_engine.api.dependencies import get_catalog_service
from lattice_engine.catalog.errors import (
    CatalogEntryNotFoundError,
    DuplicateSymbolError,
    InvalidCatalogEntryError,
)
from lattice_engine.catalog.models import (
    CatalogEntryCreate,
    CatalogEntryRead,
    CatalogEntryUpdate,
)
from lattice_engine.catalog.service import CatalogService

router = APIRouter(prefix="/catalog", tags=["catalog"])


@router.post(
    "/entries",
    response_model=CatalogEntryRead,
    status_code=status.HTTP_201_CREATED,
)
async def create_entry(
    payload: CatalogEntryCreate,
    service: CatalogService = Depends(get_catalog_service),
) -> CatalogEntryRead:
    try:
        return await service.create(payload)
    except DuplicateSymbolError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error": "duplicate_symbol", "message": str(exc)},
        ) from exc
    except InvalidCatalogEntryError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "invalid_catalog_entry", "message": str(exc)},
        ) from exc


@router.get("/entries", response_model=list[CatalogEntryRead])
async def list_entries(
    kind: str | None = Query(None, pattern="^(raw|derived)$"),
    batch_enabled: bool | None = Query(None),
    country: str | None = Query(None),
    concept: str | None = Query(None),
    frequency: str | None = Query(None),
    limit: int = Query(200, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    service: CatalogService = Depends(get_catalog_service),
) -> list[CatalogEntryRead]:
    return await service.list(
        kind=kind,
        batch_enabled=batch_enabled,
        country=country,
        concept=concept,
        frequency=frequency,
        limit=limit,
        offset=offset,
    )


@router.get("/entries/{entry_id}", response_model=CatalogEntryRead)
async def get_entry(
    entry_id: UUID,
    service: CatalogService = Depends(get_catalog_service),
) -> CatalogEntryRead:
    try:
        return await service.get(entry_id)
    except CatalogEntryNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "catalog_entry_not_found", "message": str(exc)},
        ) from exc


@router.get("/symbols/{symbol}", response_model=CatalogEntryRead)
async def get_entry_by_symbol(
    symbol: str,
    service: CatalogService = Depends(get_catalog_service),
) -> CatalogEntryRead:
    try:
        return await service.get_by_symbol(symbol)
    except CatalogEntryNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "catalog_entry_not_found", "message": str(exc)},
        ) from exc


@router.patch("/entries/{entry_id}", response_model=CatalogEntryRead)
async def update_entry(
    entry_id: UUID,
    patch: CatalogEntryUpdate,
    service: CatalogService = Depends(get_catalog_service),
) -> CatalogEntryRead:
    try:
        return await service.update(entry_id, patch)
    except CatalogEntryNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "catalog_entry_not_found", "message": str(exc)},
        ) from exc
    except DuplicateSymbolError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error": "duplicate_symbol", "message": str(exc)},
        ) from exc
    except InvalidCatalogEntryError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "invalid_catalog_entry", "message": str(exc)},
        ) from exc


@router.delete("/entries/{entry_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_entry(
    entry_id: UUID,
    service: CatalogService = Depends(get_catalog_service),
) -> Response:
    try:
        await service.delete(entry_id)
    except CatalogEntryNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "catalog_entry_not_found", "message": str(exc)},
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
