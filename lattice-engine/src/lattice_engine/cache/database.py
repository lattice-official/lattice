"""Database engine and session factory for the cache layer."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)


def create_db_engine(database_url: str):
    """Create an async SQLAlchemy engine.

    Connection string format:
        postgresql+asyncpg://user:password@localhost:5432/lattice
    """
    return create_async_engine(database_url, pool_size=10, max_overflow=20)


def create_session_factory(engine) -> async_sessionmaker[AsyncSession]:
    """Create an async session factory bound to *engine*."""
    return async_sessionmaker(engine, expire_on_commit=False)
