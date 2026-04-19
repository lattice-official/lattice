"""SQLAlchemy ORM models for the cache layer."""

from __future__ import annotations

import datetime
import uuid

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from lattice_engine.models import Base


class CalcSeries(Base):
    """One row per unique (calc_name, params_hash, as_of) combination.

    ``as_of IS NULL`` — latest-tracking, subject to staleness refresh.
    ``as_of IS NOT NULL`` — immutable point-in-time snapshot, never refreshed.
    """

    __tablename__ = "calc_series"

    id: Mapped[int] = mapped_column(primary_key=True)
    calc_name: Mapped[str] = mapped_column(String(255), nullable=False)
    params_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    params_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    calc_pack: Mapped[str] = mapped_column(String(255), nullable=False)
    cached_from: Mapped[datetime.date | None] = mapped_column(Date, nullable=True)
    cached_to: Mapped[datetime.date | None] = mapped_column(Date, nullable=True)
    as_of: Mapped[datetime.date | None] = mapped_column(Date, nullable=True)
    frequency: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'D'")
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    __table_args__ = (
        Index("idx_calc_series_name", "calc_name"),
        Index(
            "uq_calc_series_name_hash_asof",
            "calc_name",
            "params_hash",
            func.coalesce(text("as_of"), text("'1900-01-01'::date")),
            unique=True,
        ),
        Index(
            "idx_calc_series_latest",
            "calc_name",
            "params_hash",
            postgresql_where=text("as_of IS NULL"),
        ),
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


class CalcDataVintage(Base):
    """Per (calc_date, source) vintage record driving L4b staleness detection.

    Only leaf (core-data) sources are recorded — intermediate calc nodes are
    flattened via ``collect_upstream_sources()`` at compute time.
    """

    __tablename__ = "calc_data_vintage"

    series_id: Mapped[int] = mapped_column(
        ForeignKey("calc_series.id", ondelete="CASCADE"), primary_key=True
    )
    date: Mapped[datetime.date] = mapped_column(Date, primary_key=True)
    source: Mapped[str] = mapped_column(String(255), primary_key=True)
    knowledge_date: Mapped[datetime.date] = mapped_column(Date, nullable=False)
    min_obs: Mapped[datetime.date] = mapped_column(Date, nullable=False)
    max_obs: Mapped[datetime.date] = mapped_column(Date, nullable=False)

    __table_args__ = (
        Index("idx_cdv_source_obs", "source", "min_obs", "max_obs"),
        Index("idx_cdv_series_source", "series_id", "source"),
    )


class SourceRevisionLog(Base):
    """Append-only record of every revision event (``kd > obs``).

    A row is inserted for each ``(source, obs_date, knowledge_date)`` event
    where the knowledge_date strictly exceeds the observation_date — i.e.
    genuine revisions or late-arriving publications. Routine same-day appends
    never populate this table.
    """

    __tablename__ = "source_revision_log"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    source: Mapped[str] = mapped_column(String(255), nullable=False)
    obs_date: Mapped[datetime.date] = mapped_column(Date, nullable=False)
    knowledge_date: Mapped[datetime.date] = mapped_column(Date, nullable=False)
    event_ts: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        Index("idx_srl_source_event_ts", "source", "event_ts"),
        Index("idx_srl_source_obs", "source", "obs_date"),
    )


class SourceWatermark(Base):
    """Per-source fast-path watermark — max ``knowledge_date`` seen for revisions."""

    __tablename__ = "source_watermark"

    source: Mapped[str] = mapped_column(String(255), primary_key=True)
    watermark: Mapped[datetime.date] = mapped_column(Date, nullable=False)
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class SeriesRevisionCheckpoint(Base):
    """Per-series cursor into ``source_revision_log``.

    Advanced after each staleness pre-pass so repeated reads of the same
    series don't re-process already-reconciled revisions.
    """

    __tablename__ = "series_revision_checkpoint"

    series_id: Mapped[int] = mapped_column(
        ForeignKey("calc_series.id", ondelete="CASCADE"), primary_key=True
    )
    source: Mapped[str] = mapped_column(String(255), primary_key=True)
    last_event_ts: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )


class CoreDataVintage(Base):
    """Built-in vintage store for ``BuiltinVintageProvider``.

    Data team or operator inserts rows via ``POST /data/inject`` with an
    explicit ``knowledge_date``. Queries use ``ROW_NUMBER()`` to collapse to
    the latest vintage per observation, optionally filtered by ``as_of``.
    """

    __tablename__ = "core_data_vintage"

    source: Mapped[str] = mapped_column(String(255), primary_key=True)
    observation_date: Mapped[datetime.date] = mapped_column(Date, primary_key=True)
    knowledge_date: Mapped[datetime.date] = mapped_column(Date, primary_key=True)
    value: Mapped[float] = mapped_column(Double, nullable=False)
    source_revision_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        Index("idx_cdv_source_kd", "source", "knowledge_date"),
        Index(
            "idx_cdv_source_obs_kd",
            "source",
            "observation_date",
            text("knowledge_date DESC"),
        ),
    )


class CatalogEntry(Base):
    """Unified registry of derived series and raw core-data sources.

    A catalog entry is a logical symbol bound either to a (calc, params)
    pair (``kind='derived'``) or a core-data source identifier
    (``kind='raw'``). Step 14 reads the ``batch_*`` columns to drive
    scheduled recomputation. Step 17 uses the ``country/concept/frequency/
    unit/canonical/tags`` columns for dimensional discovery and ambiguity
    resolution.
    """

    __tablename__ = "catalog_entry"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    symbol: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    kind: Mapped[str] = mapped_column(Text, nullable=False)

    # Derived
    calc: Mapped[str | None] = mapped_column(Text, nullable=True)
    params: Mapped[dict | None] = mapped_column(
        JSONB(none_as_null=True), nullable=True
    )

    # Raw
    source: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Step 17 dim layer
    country: Mapped[str | None] = mapped_column(Text, nullable=True)
    concept: Mapped[str | None] = mapped_column(Text, nullable=True)
    frequency: Mapped[str | None] = mapped_column(Text, nullable=True)
    unit: Mapped[str | None] = mapped_column(Text, nullable=True)
    canonical: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    tags: Mapped[dict] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )

    # Step 14 batch fields
    batch_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    batch_history_depth: Mapped[int | None] = mapped_column(Integer, nullable=True)
    batch_history_start: Mapped[datetime.date | None] = mapped_column(Date, nullable=True)
    batch_schedule_cron: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_batch_run_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_batch_run_status: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_batch_run_error: Mapped[str | None] = mapped_column(Text, nullable=True)

    description: Mapped[str | None] = mapped_column(Text, nullable=True)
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
        CheckConstraint(
            "kind IN ('raw', 'derived')",
            name="catalog_entry_kind_valid",
        ),
        CheckConstraint(
            "(kind = 'raw'     AND source IS NOT NULL "
            "                  AND calc IS NULL "
            "                  AND params IS NULL) OR "
            "(kind = 'derived' AND calc IS NOT NULL "
            "                  AND params IS NOT NULL "
            "                  AND source IS NULL)",
            name="catalog_entry_kind_fields",
        ),
        CheckConstraint(
            "batch_history_depth IS NULL OR batch_history_start IS NULL",
            name="catalog_entry_batch_history_one_of",
        ),
        CheckConstraint(
            "NOT batch_enabled "
            "OR batch_history_depth IS NOT NULL "
            "OR batch_history_start IS NOT NULL",
            name="catalog_entry_batch_enabled_needs_history",
        ),
        CheckConstraint(
            "kind = 'derived' OR NOT batch_enabled",
            name="catalog_entry_raw_not_batch_enabled",
        ),
        Index("idx_catalog_entry_dims", "country", "concept", "frequency"),
        Index(
            "idx_catalog_entry_tags_gin",
            "tags",
            postgresql_using="gin",
        ),
        Index(
            "uq_catalog_entry_canonical",
            "country",
            "concept",
            "frequency",
            unique=True,
            postgresql_where=text("canonical = true"),
        ),
        Index(
            "idx_catalog_entry_batch_enabled",
            "batch_enabled",
            postgresql_where=text("batch_enabled = true"),
        ),
    )
