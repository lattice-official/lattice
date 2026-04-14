"""Shared test fixtures for lattice-engine tests."""

from __future__ import annotations

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine

from lattice_engine.cache.database import create_session_factory
from lattice_engine.cache.store import CacheStore
from lattice_engine.models import Base

TEST_DATABASE_URL = "postgresql+asyncpg://lattice:lattice@localhost:5432/lattice_test"


@pytest_asyncio.fixture
async def db_engine():
    """Create tables before the test, drop them after."""
    engine = create_async_engine(TEST_DATABASE_URL)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def cache_store(db_engine):
    """Provide a CacheStore wired to the test database."""
    session_factory = create_session_factory(db_engine)
    return CacheStore(session_factory)
