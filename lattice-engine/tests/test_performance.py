"""Performance benchmark tests for NFR validation.

Marked with ``@pytest.mark.e2e`` since they require real infrastructure.

Run with: ``pytest -m e2e -k performance``
"""

from __future__ import annotations

import time
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport
from sqlalchemy.ext.asyncio import create_async_engine

from lattice_engine.api.routes.calculate import router as calculate_router
from lattice_engine.cache.database import create_session_factory
from lattice_engine.cache.store import CacheStore
from lattice_engine.config import load_calc_pack_configs, load_core_data_configs
from lattice_engine.core.factory import create_registry as create_core_registry
from lattice_engine.dag.resolver import DAGResolver
from lattice_engine.execution.engine import ExecutionEngine
from lattice_engine.models import Base
from lattice_engine.registry.registry import FunctionRegistry
from lattice_engine.workers.manager import WorkerManager

pytestmark = pytest.mark.e2e

TEST_DATABASE_URL = "postgresql+asyncpg://lattice:lattice@localhost:5432/lattice_test"
ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "lattice_config.yaml"


def _can_run_e2e() -> bool:
    if not CONFIG_PATH.exists():
        return False
    try:
        configs = load_calc_pack_configs(CONFIG_PATH)
        for pack in configs:
            pack_dir = (ROOT / pack.path).resolve()
            python_path = (pack_dir / pack.python).resolve()
            if not python_path.is_file():
                return False
    except Exception:
        return False
    return True


skip_unless_e2e = pytest.mark.skipif(
    not _can_run_e2e(),
    reason="E2E environment not available",
)


@pytest_asyncio.fixture
async def client():
    db_engine = create_async_engine(TEST_DATABASE_URL)
    async with db_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = create_session_factory(db_engine)
    cache = CacheStore(session_factory)

    registry = FunctionRegistry()
    calc_pack_configs = load_calc_pack_configs(CONFIG_PATH)
    for pack in calc_pack_configs:
        manifest_path = (ROOT / pack.path / "calc_manifest.yaml").resolve()
        registry.load_calc_pack(manifest_path, pack.name)
    registry.validate()

    core_data_configs = load_core_data_configs(CONFIG_PATH)
    core_data = create_core_registry(core_data_configs)
    dag_resolver = DAGResolver(registry, core_data)

    worker_manager = WorkerManager(calc_pack_configs, registry, ROOT)
    await worker_manager.start_all()

    engine = ExecutionEngine(cache, worker_manager, core_data, dag_resolver)

    app = FastAPI()
    app.include_router(calculate_router)
    app.state.engine = engine

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c

    await worker_manager.shutdown()
    async with db_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await db_engine.dispose()


ONE_YEAR_BODY = {
    "calc": "rolling_mean",
    "params": {"source": "market_data:aapl_close", "window": 20},
    "date_range": {"start": "2025-01-02", "end": "2025-12-31"},
}


@skip_unless_e2e
class TestPerformanceNFRs:
    async def test_nfr1_cache_hit_latency(self, client: httpx.AsyncClient):
        """NFR-1: Cache hit for 1Y daily series < 200ms."""
        # Prime the cache
        resp = await client.post("/calculate", json=ONE_YEAR_BODY)
        assert resp.status_code == 200

        # Measure cache hit
        start = time.monotonic()
        resp = await client.post("/calculate", json=ONE_YEAR_BODY)
        elapsed_ms = (time.monotonic() - start) * 1000
        assert resp.status_code == 200
        assert resp.json()["metadata"]["cache_hit_pct"] == 100.0
        assert elapsed_ms < 200, f"Cache hit took {elapsed_ms:.0f}ms, expected < 200ms"

    async def test_nfr2_computation_latency(self, client: httpx.AsyncClient):
        """NFR-2: On-demand single-node computation < 2s."""
        start = time.monotonic()
        resp = await client.post("/calculate", json=ONE_YEAR_BODY)
        elapsed_ms = (time.monotonic() - start) * 1000
        assert resp.status_code == 200
        assert elapsed_ms < 2000, f"Computation took {elapsed_ms:.0f}ms, expected < 2000ms"

    async def test_nfr4_idempotency(self, client: httpx.AsyncClient):
        """NFR-4: Repeated computation produces identical results."""
        # Use a fresh calc to avoid cache from other tests
        body = {
            "calc": "rolling_mean",
            "params": {"source": "market_data:aapl_close", "window": 50},
            "date_range": {"start": "2025-01-02", "end": "2025-06-30"},
        }
        r1 = await client.post("/calculate", json=body)
        # Second request hits cache — should return identical data
        r2 = await client.post("/calculate", json=body)
        assert r1.json()["data"] == r2.json()["data"]
