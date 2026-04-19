"""SQLAlchemy declarative base for all Lattice models."""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


# Import ORM models so Alembic's Base.metadata picks them up.
from lattice_engine.cache.models import (  # noqa: E402, F401
    CalcData as CalcData,
    CalcDataVintage as CalcDataVintage,
    CalcSeries as CalcSeries,
    CatalogEntry as CatalogEntry,
    CoreDataVintage as CoreDataVintage,
    SeriesRevisionCheckpoint as SeriesRevisionCheckpoint,
    SourceRevisionLog as SourceRevisionLog,
    SourceWatermark as SourceWatermark,
)
