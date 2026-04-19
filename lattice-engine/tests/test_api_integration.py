"""Tier 2 API integration tests — real DB, real registry, mock workers."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pandas as pd
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport
from sqlalchemy.ext.asyncio import create_async_engine

from lattice_engine.api.routes.calculate import router as calculate_router
from lattice_engine.api.routes.calculations import router as calculations_router
from lattice_engine.cache.database import create_session_factory
from lattice_engine.cache.store import CacheStore
from lattice_engine.core.registry import CoreDataRegistry
from lattice_engine.dag.resolver import DAGResolver
from lattice_engine.execution.engine import ExecutionEngine
from lattice_engine.models import Base
from lattice_engine.registry.registry import FunctionRegistry
from lattice_engine.workers.manager import WorkerManager
from lattice_engine.workers.models import ComputeResult
from lattice_sdk.protocol import serialize_series

TEST_DATABASE_URL = "postgresql+asyncpg://lattice:lattice@localhost:5432/lattice_test"
FIXTURES = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_series(start: date, end: date, value: float = 1.0) -> pd.Series:
    idx = pd.bdate_range(start, end)
    return pd.Series(value, index=idx, dtype=float)


def _mock_worker_manager(registry: FunctionRegistry) -> AsyncMock:
    """Create a mock WorkerManager that computes rolling mean in-process."""
    mock = AsyncMock(spec=WorkerManager)

    async def dispatch(calc_name: str, request):
        # Simple in-process computation for integration tests.
        from lattice_sdk.protocol import deserialize_series as _deser

        inputs = {}
        for name in request.input_names:
            inputs[name] = _deser(request.inputs[name])

        if calc_name == "rolling_mean":
            data = inputs["data"]
            window = request.params["window"]
            result = data.rolling(window=window).mean()
        elif calc_name == "rolling_std":
            data = inputs["data"]
            window = request.params["window"]
            result = data.rolling(window=window).std()
        else:
            result = list(inputs.values())[0]

        return ComputeResult.from_success(
            data=serialize_series(result),
            request_id=request.request_id,
        )

    mock.dispatch = AsyncMock(side_effect=dispatch)
    return mock


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def db_engine():
    engine = create_async_engine(TEST_DATABASE_URL)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def client(db_engine):
    session_factory = create_session_factory(db_engine)
    cache = CacheStore(session_factory)

    # Load real manifest
    registry = FunctionRegistry()
    registry.load_calc_pack(FIXTURES / "valid_manifest.yaml", "test-pack")

    # Core data — return synthetic data
    core_data = CoreDataRegistry()

    from lattice_engine.core.provider import FetchResult

    class FakeCoreProvider:
        def __init__(self):
            self.prefix = "market_data"
            self._data = _make_series(date(2024, 1, 2), date(2025, 12, 31), 4.5)

        def supports_vintage(self) -> bool:
            return False

        async def fetch(
            self,
            identifier: str,
            start: date,
            end: date,
            as_of: date | None = None,
        ) -> FetchResult:
            mask = (self._data.index.date >= start) & (self._data.index.date <= end)
            sliced = self._data[mask]
            vintages = {idx.date(): idx.date() for idx in sliced.index}
            return FetchResult(data=sliced, vintages=vintages)

        async def validate(self) -> None:
            pass

    core_data.register(FakeCoreProvider())

    dag_resolver = DAGResolver(registry, core_data)
    worker_manager = _mock_worker_manager(registry)
    engine = ExecutionEngine(cache, worker_manager, core_data, dag_resolver)

    app = FastAPI()
    app.include_router(calculate_router)
    app.include_router(calculations_router)
    app.state.engine = engine
    app.state.registry = registry
    app.state.dag_resolver = dag_resolver

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestIntegrationCalculate:
    async def test_compute_and_return(self, client: httpx.AsyncClient):
        resp = await client.post("/calculate", json={
            "calc": "rolling_mean",
            "params": {"source": "market_data:test_rate", "window": 5},
            "date_range": {"start": "2025-01-02", "end": "2025-03-31"},
        })
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["data"]) > 0
        assert body["metadata"]["dag_nodes"] == 2
        assert body["metadata"]["calc_pack"] == "test-pack"
        assert isinstance(body["metadata"]["computed_dates"], list)

    async def test_cache_hit_on_second_request(self, client: httpx.AsyncClient):
        body = {
            "calc": "rolling_mean",
            "params": {"source": "market_data:test_rate", "window": 5},
            "date_range": {"start": "2025-01-02", "end": "2025-03-31"},
        }
        # First request — computes
        r1 = await client.post("/calculate", json=body)
        assert r1.status_code == 200
        assert r1.json()["metadata"]["computed_nodes"] > 0

        # Second request — cache hit
        r2 = await client.post("/calculate", json=body)
        assert r2.status_code == 200
        meta = r2.json()["metadata"]
        assert meta["cache_hit_pct"] == 100.0
        assert meta["computed_nodes"] == 0
        assert len(meta["cached_dates"]) > 0
        assert len(meta["computed_dates"]) == 0

    async def test_idempotent_results(self, client: httpx.AsyncClient):
        body = {
            "calc": "rolling_mean",
            "params": {"source": "market_data:test_rate", "window": 5},
            "date_range": {"start": "2025-01-02", "end": "2025-02-28"},
        }
        r1 = await client.post("/calculate", json=body)
        r2 = await client.post("/calculate", json=body)
        assert r1.json()["data"] == r2.json()["data"]


class TestIntegrationListings:
    async def test_calculations_list(self, client: httpx.AsyncClient):
        resp = await client.get("/calculations")
        assert resp.status_code == 200
        names = {c["name"] for c in resp.json()["calculations"]}
        assert "rolling_mean" in names

    async def test_graph_endpoint(self, client: httpx.AsyncClient):
        resp = await client.get(
            "/calculations/rolling_mean/graph",
            params={
                "params": '{"source": "market_data:test_rate", "window": 5}',
                "start": "2025-01-02",
                "end": "2025-03-31",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["nodes"]) == 2
        assert len(body["edges"]) == 1
