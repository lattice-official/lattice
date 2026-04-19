"""ORM model for the ``source_release_schedule`` table."""

from __future__ import annotations

import datetime

from sqlalchemy import (
    BigInteger,
    Date,
    DateTime,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from lattice_engine.models import Base


class SourceReleaseSchedule(Base):
    """One row per (source, observation_period).

    - ``expected_release_ts`` is when the data is *scheduled* to publish.
    - ``actual_release_ts`` is filled when the data actually arrives (via
      ``POST /data/releases`` or by the staleness evaluator observing a
      watermark tick).
    - ``grace_period_bd`` overrides the per-source config default; ``NULL``
      means "use the config default".
    - ``last_alerted_at`` deduplicates late-release events so the
      evaluator doesn't spam on every read.
    """

    __tablename__ = "source_release_schedule"

    id: Mapped[int] = mapped_column(
        BigInteger, primary_key=True, autoincrement=True
    )
    source: Mapped[str] = mapped_column(Text, nullable=False)
    observation_period: Mapped[datetime.date] = mapped_column(
        Date, nullable=False
    )
    expected_release_ts: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    actual_release_ts: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    grace_period_bd: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    last_alerted_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    __table_args__ = (
        UniqueConstraint(
            "source", "observation_period", name="uq_source_release_obs"
        ),
        Index(
            "idx_source_release_expected",
            "source",
            "expected_release_ts",
        ),
        Index(
            "idx_source_release_late",
            "source",
            "expected_release_ts",
            postgresql_where=text("actual_release_ts IS NULL"),
        ),
    )
