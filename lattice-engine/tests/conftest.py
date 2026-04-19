"""Shared test fixtures for lattice-engine tests."""

from __future__ import annotations

import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine

from lattice_engine.cache.database import create_session_factory
from lattice_engine.cache.revision_log import RevisionLog
from lattice_engine.cache.store import CacheStore
from lattice_engine.cache.watermark import WatermarkStore
from lattice_engine.catalog.service import CatalogService
from lattice_engine.models import Base

TEST_DATABASE_URL = "postgresql+asyncpg://lattice:lattice@localhost:5432/lattice_test"


@pytest_asyncio.fixture
async def db_engine():
    """Create tables before the test, drop them after."""
    from sqlalchemy import text

    engine = create_async_engine(TEST_DATABASE_URL)
    async with engine.begin() as conn:
        # ``catalog_entry`` uses ``gen_random_uuid()`` as a server default,
        # supplied by the pgcrypto extension. Alembic creates it; the
        # metadata-only path used here must do the same.
        await conn.execute(text('CREATE EXTENSION IF NOT EXISTS "pgcrypto"'))
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def session_factory(db_engine):
    """Provide an async session factory wired to the test database."""
    return create_session_factory(db_engine)


@pytest_asyncio.fixture
async def cache_store(session_factory):
    """Provide a CacheStore wired to the test database."""
    return CacheStore(session_factory)


@pytest_asyncio.fixture
async def watermark_store(session_factory):
    """Fresh WatermarkStore for each test (empty DB + empty in-memory dict)."""
    store = WatermarkStore(session_factory)
    await store.load()  # no-op on empty DB, sets _loaded=True
    return store


@pytest_asyncio.fixture
async def revision_log(session_factory):
    """RevisionLog DAO for each test."""
    return RevisionLog(session_factory)


@pytest_asyncio.fixture
async def catalog_service(session_factory):
    """CatalogService against the per-test database."""
    return CatalogService(session_factory)
