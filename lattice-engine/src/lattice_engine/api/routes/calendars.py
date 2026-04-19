"""Admin endpoints for managing DB-seeded business-day calendars.

Follows the Step 17 REST-admin convention: no auth currently; operators
bulk-upsert calendar holidays here so the engine can treat each named
calendar as ``Mon-Fri \\ holidays`` over its working range.
"""

from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from lattice_engine.api.dependencies import get_db_session
from lattice_engine.calendars.models import CalendarHoliday

router = APIRouter(prefix="/admin/calendars", tags=["calendars"])


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class HolidayIn(BaseModel):
    calendar_name: str = Field(..., min_length=1, max_length=64)
    holiday_date: date
    description: str | None = None


class HolidayOut(BaseModel):
    calendar_name: str
    holiday_date: date
    description: str | None


class BulkUpsertRequest(BaseModel):
    holidays: list[HolidayIn]
    replace_calendars: list[str] = Field(
        default_factory=list,
        description=(
            "Calendar names whose existing rows should be deleted before "
            "inserting the payload's holidays. Use this to replace a "
            "calendar wholesale; otherwise upserts are additive."
        ),
    )


class BulkUpsertResponse(BaseModel):
    upserted: int
    deleted: int
    calendars: list[str]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post(
    "",
    response_model=BulkUpsertResponse,
    status_code=status.HTTP_200_OK,
)
async def bulk_upsert_holidays(
    payload: BulkUpsertRequest,
    session: AsyncSession = Depends(get_db_session),
) -> BulkUpsertResponse:
    """Bulk upsert calendar holidays.

    Conflicts on ``(calendar_name, holiday_date)`` update the
    ``description`` column.  Pass ``replace_calendars`` to wipe existing
    holidays for the named calendars first (useful when re-seeding after
    vendor drift).
    """
    if not payload.holidays and not payload.replace_calendars:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="payload is empty",
        )

    deleted = 0
    if payload.replace_calendars:
        result = await session.execute(
            delete(CalendarHoliday).where(
                CalendarHoliday.calendar_name.in_(payload.replace_calendars)
            )
        )
        deleted = result.rowcount or 0

    if payload.holidays:
        rows = [h.model_dump() for h in payload.holidays]
        stmt = pg_insert(CalendarHoliday).values(rows)
        stmt = stmt.on_conflict_do_update(
            index_elements=["calendar_name", "holiday_date"],
            set_={"description": stmt.excluded.description},
        )
        await session.execute(stmt)

    await session.commit()

    touched = {h.calendar_name for h in payload.holidays} | set(
        payload.replace_calendars
    )
    return BulkUpsertResponse(
        upserted=len(payload.holidays),
        deleted=deleted,
        calendars=sorted(touched),
    )


@router.get("", response_model=list[HolidayOut])
async def list_holidays(
    calendar_name: str | None = Query(None),
    from_date: date | None = Query(None, alias="from"),
    to_date: date | None = Query(None, alias="to"),
    limit: int = Query(1000, ge=1, le=10000),
    session: AsyncSession = Depends(get_db_session),
) -> list[HolidayOut]:
    """List calendar holidays, optionally filtered by calendar and date range."""
    stmt = select(CalendarHoliday)
    if calendar_name is not None:
        stmt = stmt.where(CalendarHoliday.calendar_name == calendar_name)
    if from_date is not None:
        stmt = stmt.where(CalendarHoliday.holiday_date >= from_date)
    if to_date is not None:
        stmt = stmt.where(CalendarHoliday.holiday_date <= to_date)
    stmt = stmt.order_by(
        CalendarHoliday.calendar_name, CalendarHoliday.holiday_date
    ).limit(limit)

    rows = (await session.execute(stmt)).scalars().all()
    return [
        HolidayOut(
            calendar_name=r.calendar_name,
            holiday_date=r.holiday_date,
            description=r.description,
        )
        for r in rows
    ]


@router.delete("/{calendar_name}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_calendar(
    calendar_name: str,
    session: AsyncSession = Depends(get_db_session),
) -> Response:
    """Delete all holidays for a named calendar."""
    await session.execute(
        delete(CalendarHoliday).where(
            CalendarHoliday.calendar_name == calendar_name
        )
    )
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
