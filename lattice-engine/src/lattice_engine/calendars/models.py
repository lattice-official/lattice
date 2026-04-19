"""ORM model for the ``calendar_holidays`` table.

Stores holidays (non-business days) per named calendar.  A calendar's
business days are derived at load time as ``Mon-Fri \\ holidays`` over a
range.  Rows are admin-owned and upserted via ``POST /admin/calendars``.
"""

from __future__ import annotations

import datetime

from sqlalchemy import Date, DateTime, Index, PrimaryKeyConstraint, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from lattice_engine.models import Base


class CalendarHoliday(Base):
    """One row per (calendar_name, holiday_date)."""

    __tablename__ = "calendar_holidays"

    calendar_name: Mapped[str] = mapped_column(Text, nullable=False)
    holiday_date: Mapped[datetime.date] = mapped_column(Date, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        PrimaryKeyConstraint(
            "calendar_name", "holiday_date", name="pk_calendar_holidays"
        ),
        Index("idx_calendar_holidays_name", "calendar_name"),
    )
