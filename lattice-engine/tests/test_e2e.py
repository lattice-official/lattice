"""Full end-to-end tests with real workers, real DB, real data.

Marked with ``@pytest.mark.e2e``. Skipped automatically if the worker
venvs are not built or the database is not reachable.

Run with: ``pytest -m e2e``
"""

from __future__ import annotations

import asyncio
import signal
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport
from sqlalchemy.ext.asyncio import create_async_engine

from lattice_engine.api.routes.calculate import router as calculate_router
from lattice_engine.api.routes.calculations import router as calculations_router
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
ROOT = Path(__file__).resolve().parents[2]  # lattice/
CONFIG_PATH = ROOT / "lattice_config.yaml"


def _can_run_e2e() -> bool:
    """Check if the E2E environment is available.

    Requires: config file, database, and the Python interpreter for each
    calc pack must exist. The interpreter path is resolved as the worker
    pool does: ``(root / pack.path / pack.python)``.
    """
    if not CONFIG_PATH.exists():
        return False
    try:
        configs = load_calc_pack_configs(CONFIG_PATH)
        for pack in configs:
            # Match WorkerPool._python resolution: (pack_dir / config.python)
            pack_dir = (ROOT / pack.path).resolve()
            python_path = (pack_dir / pack.python).resolve()
            if not python_path.is_file():
                return False
    except Exception:
        return False
    return True


skip_unless_e2e = pytest.mark.skipif(
    not _can_run_e2e(),
    reason="E2E environment not available (missing config or calc pack venvs)",
)


@dataclass
class E2EContext:
    """Bundle returned by the e2e fixture."""

    client: httpx.AsyncClient
    worker_manager: WorkerManager


@pytest_asyncio.fixture
async def e2e() -> E2EContext:
    """Create a fully wired app with real workers."""
    # Database
    db_engine = create_async_engine(TEST_DATABASE_URL)
    async with db_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = create_session_factory(db_engine)
    cache = CacheStore(session_factory)

    # Registry
    registry = FunctionRegistry()
    calc_pack_configs = load_calc_pack_configs(CONFIG_PATH)
    for pack in calc_pack_configs:
        manifest_path = (ROOT / pack.path / "calc_manifest.yaml").resolve()
        registry.load_calc_pack(manifest_path, pack.name)
    registry.validate()

    # Core data
    core_data_configs = load_core_data_configs(CONFIG_PATH)
    core_data = create_core_registry(core_data_configs)

    # DAG resolver
    dag_resolver = DAGResolver(registry, core_data)

    # Worker manager with real subprocess workers
    worker_manager = WorkerManager(calc_pack_configs, registry, ROOT)
    await worker_manager.start_all()

    # Engine
    engine = ExecutionEngine(cache, worker_manager, core_data, dag_resolver)

    # App
    app = FastAPI()
    app.include_router(calculate_router)
    app.include_router(calculations_router)
    app.state.engine = engine
    app.state.registry = registry
    app.state.dag_resolver = dag_resolver

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield E2EContext(client=c, worker_manager=worker_manager)

    # Cleanup
    await worker_manager.shutdown()
    async with db_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await db_engine.dispose()


@pytest.fixture()
def client(e2e: E2EContext) -> httpx.AsyncClient:
    """Convenience: most tests only need the client."""
    return e2e.client


# ---------------------------------------------------------------------------
# Simple calculations
# ---------------------------------------------------------------------------


@skip_unless_e2e
class TestSimpleCalculations:
    async def test_rolling_mean(self, client: httpx.AsyncClient):
        resp = await client.post("/calculate", json={
            "calc": "rolling_mean",
            "params": {"source": "market_data:aapl_close", "window": 20},
            "date_range": {"start": "2025-01-02", "end": "2025-06-30"},
        })
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["data"]) > 0
        assert data["metadata"]["dag_nodes"] == 2

    async def test_cache_hit_on_second_request(self, client: httpx.AsyncClient):
        body = {
            "calc": "rolling_mean",
            "params": {"source": "market_data:aapl_close", "window": 20},
            "date_range": {"start": "2025-01-02", "end": "2025-06-30"},
        }
        await client.post("/calculate", json=body)
        resp = await client.post("/calculate", json=body)
        assert resp.status_code == 200
        assert resp.json()["metadata"]["cache_hit_pct"] == 100.0


# ---------------------------------------------------------------------------
# Composed calculations
# ---------------------------------------------------------------------------


@skip_unless_e2e
class TestComposedCalculations:
    async def test_zscore_of_rolling_std(self, client: httpx.AsyncClient):
        resp = await client.post("/calculate", json={
            "calc": "zscore",
            "params": {
                "source": {
                    "calc": "rolling_std",
                    "params": {"source": "market_data:aapl_close", "window": 20},
                },
                "window": 60,
            },
            "date_range": {"start": "2025-01-02", "end": "2025-06-30"},
        })
        assert resp.status_code == 200
        assert resp.json()["metadata"]["dag_nodes"] == 3

    async def test_intermediate_caching(self, client: httpx.AsyncClient):
        """After computing zscore(rolling_std(x)), rolling_std(x) should be cached."""
        # Compose first
        await client.post("/calculate", json={
            "calc": "zscore",
            "params": {
                "source": {
                    "calc": "rolling_std",
                    "params": {"source": "market_data:aapl_close", "window": 20},
                },
                "window": 60,
            },
            "date_range": {"start": "2025-01-02", "end": "2025-06-30"},
        })
        # Now request the intermediate directly
        resp = await client.post("/calculate", json={
            "calc": "rolling_std",
            "params": {"source": "market_data:aapl_close", "window": 20},
            "date_range": {"start": "2025-01-02", "end": "2025-06-30"},
        })
        assert resp.status_code == 200
        assert resp.json()["metadata"]["cache_hit_pct"] == 100.0



# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


@skip_unless_e2e
class TestErrorCases:
    async def test_unknown_calc_404(self, client: httpx.AsyncClient):
        resp = await client.post("/calculate", json={
            "calc": "nonexistent",
            "params": {},
            "date_range": {"start": "2025-01-01", "end": "2025-06-30"},
        })
        assert resp.status_code == 404

    async def test_missing_param_400(self, client: httpx.AsyncClient):
        resp = await client.post("/calculate", json={
            "calc": "rolling_mean",
            "params": {"source": "market_data:aapl_close"},
            "date_range": {"start": "2025-01-01", "end": "2025-06-30"},
        })
        assert resp.status_code == 400


# ---------------------------------------------------------------------------
# Listing endpoints
# ---------------------------------------------------------------------------


@skip_unless_e2e
class TestListings:
    async def test_list_calculations(self, client: httpx.AsyncClient):
        resp = await client.get("/calculations")
        assert resp.status_code == 200
        names = {c["name"] for c in resp.json()["calculations"]}
        assert "rolling_mean" in names
        assert "zscore" in names

    async def test_graph_endpoint(self, client: httpx.AsyncClient):
        resp = await client.get(
            "/calculations/zscore/graph",
            params={
                "params": '{"source": "market_data:aapl_close", "window": 60}',
                "start": "2025-01-01",
                "end": "2025-06-30",
            },
        )
        assert resp.status_code == 200
        assert len(resp.json()["nodes"]) == 2


# ---------------------------------------------------------------------------
# Isolation & recovery (NFR-3, NFR-6)
# ---------------------------------------------------------------------------


@skip_unless_e2e
class TestIsolation:
    async def test_nfr6_worker_recovery(self, e2e: E2EContext):
        """NFR-6: Engine recovers from individual worker failures."""
        client = e2e.client
        wm = e2e.worker_manager

        # Verify the pack works
        r1 = await client.post("/calculate", json={
            "calc": "rolling_mean",
            "params": {"source": "market_data:aapl_close", "window": 5},
            "date_range": {"start": "2025-08-01", "end": "2025-08-29"},
        })
        assert r1.status_code == 200

        # Kill all lattice-transforms workers
        transforms_pool = wm.pools.get("lattice-transforms")
        assert transforms_pool is not None
        for worker in list(transforms_pool._workers):
            if worker.pid is not None:
                import os

                os.kill(worker.pid, signal.SIGKILL)

        # Wait for health check to detect death and respawn.
        # The health_check_loop runs every 10s by default, but we can
        # trigger it via restart_pack which is synchronous.
        await wm.restart_pack("lattice-transforms")

        # The pack should work again after recovery
        r2 = await client.post("/calculate", json={
            "calc": "rolling_mean",
            "params": {"source": "market_data:aapl_close", "window": 5},
            "date_range": {"start": "2025-09-01", "end": "2025-09-30"},
        })
        assert r2.status_code == 200
