"""SQLAlchemy declarative base for all Lattice models."""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


# Import ORM models so Alembic's Base.metadata picks them up.
from lattice_engine.cache.models import CalcData as CalcData  # noqa: E402, F401
from lattice_engine.cache.models import CalcSeries as CalcSeries  # noqa: E402, F401
