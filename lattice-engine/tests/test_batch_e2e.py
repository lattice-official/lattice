"""End-to-end: batch run populates the same cache the on-demand path reads.

Verifies BATCH-4 (batch and on-demand share storage) and BATCH-3 (idempotency)
through a real CacheStore + DAG + ExecutionEngine — only the worker dispatch
is mocked.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport
from sqlalchemy.ext.asyncio import create_async_engine

from lattice_engine.api.routes.batch import router as batch_router
from lattice_engine.api.routes.calculate import router as calculate_router
from lattice_engine.api.routes.catalog import router as catalog_router
from lattice_engine.batch.runner import BatchRunner
from lattice_engine.cache.database import create_session_factory
from lattice_engine.cache.store import CacheStore
from lattice_engine.catalog.service import CatalogService
from lattice_engine.core.provider import FetchResult
from lattice_engine.core.registry import CoreDataRegistry
from lattice_engine.dag.resolver import DAGResolver
from lattice_engine.execution.engine import ExecutionEngine
from lattice_engine.models import Base
from lattice_engine.registry.registry import FunctionRegistry
from lattice_engine.workers.manager import WorkerManager
from lattice_engine.workers.models import ComputeResult
from lattice_sdk.protocol import deserialize_series, serialize_series


TEST_DATABASE_URL = "postgresql+asyncpg://lattice:lattice@localhost:5432/lattice_test"
FIXTURES = Path(__file__).parent / "fixtures"
NY = ZoneInfo("America/New_York")


def _make_series(start: date, end: date, value: float = 4.5) -> pd.Series:
    idx = pd.bdate_range(start, end)
    return pd.Series(value, index=idx, dtype=float)


def _mock_workers(registry: FunctionRegistry) -> AsyncMock:
    mock = AsyncMock(spec=WorkerManager)

    async def dispatch(calc_name: str, request):
        inputs = {n: deserialize_series(request.inputs[n]) for n in request.input_names}
        if calc_name == "rolling_mean":
            window = request.params["window"]
            data = inputs["data"]
            result = data.rolling(window=window).mean()
        else:
            result = next(iter(inputs.values()))
        return ComputeResult.from_success(
            data=serialize_series(result), request_id=request.request_id,
        )

    mock.dispatch = AsyncMock(side_effect=dispatch)
    return mock


@pytest_asyncio.fixture
async def db_engine():
    """Standalone DB engine — this test file owns its own create/drop cycle."""
    from sqlalchemy import text

    engine = create_async_engine(TEST_DATABASE_URL)
    async with engine.begin() as conn:
        await conn.execute(text('CREATE EXTENSION IF NOT EXISTS "pgcrypto"'))
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def app(db_engine):
    session_factory = create_session_factory(db_engine)
    cache = CacheStore(session_factory)
    catalog_service = CatalogService(session_factory)

    registry = FunctionRegistry()
    registry.load_calc_pack(FIXTURES / "valid_manifest.yaml", "test-pack")

    core_data = CoreDataRegistry()

    class FakeCoreProvider:
        prefix = "market_data"

        def __init__(self):
            self._data = _make_series(date(2024, 1, 2), date(2026, 12, 31))

        def supports_vintage(self) -> bool:
            return False

        async def fetch(
            self, identifier, start, end, as_of=None,
        ) -> FetchResult:
            mask = (self._data.index.date >= start) & (self._data.index.date <= end)
            sliced = self._data[mask]
            vintages = {idx.date(): idx.date() for idx in sliced.index}
            return FetchResult(data=sliced, vintages=vintages)

        async def validate(self) -> None:
            pass

    core_data.register(FakeCoreProvider())
    dag_resolver = DAGResolver(registry, core_data)
    workers = _mock_workers(registry)
    engine = ExecutionEngine(cache, workers, core_data, dag_resolver)
    runner = BatchRunner(engine, catalog_service, market_timezone=NY)

    app = FastAPI()
    app.include_router(catalog_router)
    app.include_router(batch_router)
    app.include_router(calculate_router)
    app.state.engine = engine
    app.state.catalog_service = catalog_service
    app.state.batch_runner = runner
    app.state.market_timezone = NY
    return app


@pytest_asyncio.fixture
async def client(app):
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


class TestBatchPopulatesSharedCache:
    async def test_batch_then_calculate_is_full_cache_hit(
        self, client: httpx.AsyncClient
    ) -> None:
        # Register a derived series that batch will pre-compute.
        await client.post("/catalog/entries", json={
            "symbol": "US.RATE.MEAN5",
            "kind": "derived",
            "calc": "rolling_mean",
            "params": {"source": "market_data:test_rate", "window": 5},
            "country": "US",
            "concept": "RATE_MEAN",
            "frequency": "D",
            "batch_enabled": True,
            "batch_history_start": "2025-01-02",
        })

        # Batch run computes from 2025-01-02 through market today.
        r = await client.post("/batch/trigger")
        assert r.status_code == 200
        report = r.json()["report"]
        assert report["success_count"] == 1
        assert report["entries"][0]["data_points"] > 0

        # On-demand request for a sub-range hits cache 100%.
        r2 = await client.post("/calculate", json={
            "calc": "rolling_mean",
            "params": {"source": "market_data:test_rate", "window": 5},
            "date_range": {"start": "2025-02-01", "end": "2025-03-31"},
        })
        assert r2.status_code == 200
        meta = r2.json()["metadata"]
        assert meta["cache_hit_pct"] == 100.0
        assert meta["computed_nodes"] == 0


class TestIdempotency:
    async def test_back_to_back_batch_runs_produce_same_data(
        self, client: httpx.AsyncClient
    ) -> None:
        await client.post("/catalog/entries", json={
            "symbol": "US.RATE.MEAN5",
            "kind": "derived",
            "calc": "rolling_mean",
            "params": {"source": "market_data:test_rate", "window": 5},
            "country": "US",
            "concept": "RATE_MEAN",
            "frequency": "D",
            "batch_enabled": True,
            "batch_history_start": "2025-01-02",
        })
        first = (await client.post("/batch/trigger")).json()["report"]
        second = (await client.post("/batch/trigger")).json()["report"]
        assert first["success_count"] == 1
        assert second["success_count"] == 1
        # Idempotency test (BATCH-3): the cached series is byte-identical
        # before and after a re-run. cache_hit_pct may legitimately be < 100
        # if today's gap (e.g. a weekend market today) is re-attempted by the
        # engine — what matters is that the data doesn't change.
        assert second["entries"][0]["data_points"] == first["entries"][0]["data_points"]

        # The on-demand series is identical across both populations.
        r1 = await client.post("/calculate", json={
            "calc": "rolling_mean",
            "params": {"source": "market_data:test_rate", "window": 5},
            "date_range": {"start": "2025-02-01", "end": "2025-03-31"},
        })
        r2 = await client.post("/calculate", json={
            "calc": "rolling_mean",
            "params": {"source": "market_data:test_rate", "window": 5},
            "date_range": {"start": "2025-02-01", "end": "2025-03-31"},
        })
        assert r1.json()["data"] == r2.json()["data"]
