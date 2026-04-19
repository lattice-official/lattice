"""Release calendar endpoints.

Follows the Step 17 REST-admin convention (no auth).  Three endpoints:

- ``POST /data/releases`` — bulk upsert of expected/actual release slots
  from external schedule systems (Bloomberg ECO, internal tracker, etc.).
- ``GET /data/releases`` — filterable timeline with per-row status
  (``not_yet_due`` / ``on_time`` / ``late`` / ``missing``) plus
  ``days_late`` when appropriate.
- ``POST /data/releases/evaluate`` — run the staleness evaluator on demand
  (operator cron hits this; evaluator also runs lazily on
  ``GET /data/releases`` and ``GET /data/status``).
"""

from __future__ import annotations

from datetime import date, datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from lattice_engine.api.dependencies import get_release_service
from lattice_engine.releases.service import (
    ReleaseCalendarService,
    ReleaseSlot,
    ReleaseStatus,
)


router = APIRouter(prefix="/data/releases", tags=["releases"])


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class ReleaseSlotIn(BaseModel):
    source: str
    observation_period: date
    expected_release_ts: datetime
    actual_release_ts: datetime | None = None
    grace_period_bd: int | None = None


class ReleaseSlotOut(BaseModel):
    source: str
    observation_period: date
    expected_release_ts: datetime
    actual_release_ts: datetime | None
    grace_period_bd: int | None
    last_alerted_at: datetime | None
    status: str
    is_late: bool
    days_late: float | None = None


class BulkUpsertRequest(BaseModel):
    slots: list[ReleaseSlotIn] = Field(..., min_length=1)


class BulkUpsertResponse(BaseModel):
    upserted: int


class EvaluateResponse(BaseModel):
    emitted: int
    events: list[dict]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post(
    "",
    response_model=BulkUpsertResponse,
    status_code=status.HTTP_200_OK,
)
async def upsert_releases(
    payload: BulkUpsertRequest,
    service: ReleaseCalendarService = Depends(get_release_service),
) -> BulkUpsertResponse:
    """Bulk upsert release slots.

    Conflicts on ``(source, observation_period)`` update
    ``expected_release_ts`` and ``grace_period_bd``, and adopt the
    incoming ``actual_release_ts`` if the incoming row carries one (NULL
    incoming values preserve any previously recorded actual).
    """
    slots = [
        ReleaseSlot(
            source=s.source,
            observation_period=s.observation_period,
            expected_release_ts=s.expected_release_ts,
            actual_release_ts=s.actual_release_ts,
            grace_period_bd=s.grace_period_bd,
        )
        for s in payload.slots
    ]
    upserted = await service.upsert_slots(slots)
    return BulkUpsertResponse(upserted=upserted)


@router.get("", response_model=list[ReleaseSlotOut])
async def list_releases(
    source: str | None = Query(None),
    from_date: date | None = Query(None, alias="from"),
    to_date: date | None = Query(None, alias="to"),
    status_filter: str | None = Query(
        None,
        alias="status",
        pattern="^(not_yet_due|on_time|late|missing)$",
    ),
    service: ReleaseCalendarService = Depends(get_release_service),
) -> list[ReleaseSlotOut]:
    """List release slots with computed status.

    Lazily runs the staleness evaluator as a side effect so callers that
    poll this endpoint get fresh event emissions without a separate cron.
    """
    now = datetime.now(timezone.utc)
    rows = await service.list_slots(
        source=source,
        from_date=from_date,
        to_date=to_date,
        status=ReleaseStatus(status_filter) if status_filter else None,
        now=now,
    )
    # Fire-and-forget evaluator pass for any late/missing rows we observe.
    await service.evaluate(source=source, now=now)

    out: list[ReleaseSlotOut] = []
    for row, row_status in rows:
        days_late: float | None = None
        if row_status in (ReleaseStatus.LATE, ReleaseStatus.MISSING):
            days_late = round(
                (now - row.expected_release_ts).total_seconds() / 86400, 2
            )
        out.append(
            ReleaseSlotOut(
                source=row.source,
                observation_period=row.observation_period,
                expected_release_ts=row.expected_release_ts,
                actual_release_ts=row.actual_release_ts,
                grace_period_bd=row.grace_period_bd,
                last_alerted_at=row.last_alerted_at,
                status=row_status.value,
                is_late=row_status is ReleaseStatus.LATE
                or row_status is ReleaseStatus.MISSING,
                days_late=days_late,
            )
        )
    return out


@router.post("/evaluate", response_model=EvaluateResponse)
async def evaluate_releases(
    source: str | None = Query(None),
    service: ReleaseCalendarService = Depends(get_release_service),
) -> EvaluateResponse:
    """Run the staleness evaluator; emit ``release_late`` events.

    Designed for operator-driven cron (``POST`` from an external
    scheduler on a regular cadence).  Idempotent within the dedupe window
    (``last_alerted_at`` within the last hour suppresses re-emission).
    """
    events = await service.evaluate(source=source)
    return EvaluateResponse(emitted=len(events), events=events)
