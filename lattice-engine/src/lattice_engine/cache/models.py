"""SQLAlchemy ORM models for the cache layer."""

from __future__ import annotations

import datetime

from sqlalchemy import (
    Date,
    DateTime,
    Double,
    ForeignKey,
    Index,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from lattice_engine.models import Base


class CalcSeries(Base):
    """One row per unique (calc_name, params_hash) combination."""

    __tablename__ = "calc_series"

    id: Mapped[int] = mapped_column(primary_key=True)
    calc_name: Mapped[str] = mapped_column(String(255), nullable=False)
    params_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    params_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    calc_pack: Mapped[str] = mapped_column(String(255), nullable=False)
    cached_from: Mapped[datetime.date | None] = mapped_column(Date, nullable=True)
    cached_to: Mapped[datetime.date | None] = mapped_column(Date, nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    __table_args__ = (
        UniqueConstraint("calc_name", "params_hash", name="uq_calc_series_name_hash"),
        Index("idx_calc_series_name", "calc_name"),
    )


class CalcData(Base):
    """One row per date per series — the actual time series values."""

    __tablename__ = "calc_data"

    series_id: Mapped[int] = mapped_column(
        ForeignKey("calc_series.id"), primary_key=True
    )
    date: Mapped[datetime.date] = mapped_column(Date, primary_key=True)
    value: Mapped[float] = mapped_column(Double, nullable=False)

    __table_args__ = (
        Index("idx_calc_data_series_date", "series_id", "date"),
    )
