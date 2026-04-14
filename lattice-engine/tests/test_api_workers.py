"""Tier 1 tests for GET /workers/status, POST /workers/restart, GET /health."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI
from httpx import ASGITransport

from lattice_engine.api.routes.health import router as health_router
from lattice_engine.api.routes.workers import router as workers_router
from lattice_engine.workers.models import ManagerStatus, PoolStatus, WorkerStatus

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_manager_status() -> ManagerStatus:
    return ManagerStatus(
        pools=[
            PoolStatus(
                calc_pack="lattice-transforms",
                workers=[
                    WorkerStatus(
                        worker_id="w1",
                        pid=12345,
                        state="ready",
                        calculations=["rolling_mean", "rolling_std"],
                        last_heartbeat="2025-01-01T00:00:00Z",
                        started_at="2025-01-01T00:00:00Z",
                        uptime_seconds=3600.0,
                    )
                ],
                max_workers=2,
                restart_policy="always",
            )
        ]
    )


@pytest.fixture()
def manager_mock() -> MagicMock:
    mock = MagicMock()
    mock.get_status.return_value = _make_manager_status()
    mock.restart_pack = AsyncMock()
    return mock


@pytest.fixture()
async def client(manager_mock: AsyncMock):
    app = FastAPI()
    app.include_router(workers_router)
    app.include_router(health_router)
    app.state.worker_manager = manager_mock

    # Mock session factory for health check
    session_mock = AsyncMock()
    session_mock.__aenter__ = AsyncMock(return_value=session_mock)
    session_mock.__aexit__ = AsyncMock(return_value=False)
    session_mock.execute = AsyncMock()

    factory_mock = MagicMock(return_value=session_mock)
    app.state.session_factory = factory_mock

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# ---------------------------------------------------------------------------
# GET /workers/status
# ---------------------------------------------------------------------------


class TestWorkersStatus:
    async def test_returns_pool_info(self, client: httpx.AsyncClient):
        resp = await client.get("/workers/status")
        assert resp.status_code == 200
        body = resp.json()
        assert "pools" in body
        assert len(body["pools"]) == 1
        pool = body["pools"][0]
        assert pool["calc_pack"] == "lattice-transforms"
        assert pool["max_workers"] == 2
        assert len(pool["workers"]) == 1
        assert pool["workers"][0]["state"] == "ready"
        assert pool["workers"][0]["pid"] == 12345


# ---------------------------------------------------------------------------
# POST /workers/restart
# ---------------------------------------------------------------------------


class TestWorkersRestart:
    async def test_restart_valid_pack(
        self, client: httpx.AsyncClient, manager_mock: AsyncMock
    ):
        resp = await client.post(
            "/workers/restart",
            json={"calc_pack": "lattice-transforms"},
        )
        assert resp.status_code == 200
        assert resp.json() == {"status": "restarted", "calc_pack": "lattice-transforms"}
        manager_mock.restart_pack.assert_called_once_with("lattice-transforms")

    async def test_restart_unknown_pack_404(
        self, client: httpx.AsyncClient, manager_mock: AsyncMock
    ):
        manager_mock.restart_pack.side_effect = ValueError("Unknown calc pack")
        resp = await client.post(
            "/workers/restart",
            json={"calc_pack": "nonexistent"},
        )
        assert resp.status_code == 404
        assert resp.json()["detail"]["error"] == "unknown_calc_pack"


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


class TestHealth:
    async def test_healthy(self, client: httpx.AsyncClient):
        resp = await client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["database"] == "ok"
        assert body["workers"]["total_pools"] == 1
        assert body["workers"]["healthy_pools"] == 1

    async def test_degraded_when_workers_unhealthy(
        self, client: httpx.AsyncClient, manager_mock: AsyncMock
    ):
        # Override with no healthy workers
        manager_mock.get_status.return_value = ManagerStatus(
            pools=[
                PoolStatus(
                    calc_pack="test",
                    workers=[
                        WorkerStatus(
                            worker_id="w1", pid=None, state="dead",
                            calculations=[], last_heartbeat=None,
                            started_at=None, uptime_seconds=None,
                        )
                    ],
                    max_workers=1,
                    restart_policy="always",
                )
            ]
        )
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "degraded"

    async def test_unhealthy_when_db_down(self, client: httpx.AsyncClient):
        app = client._transport.app  # type: ignore[attr-defined]
        # Make session factory raise
        bad_session = AsyncMock()
        bad_session.__aenter__ = AsyncMock(return_value=bad_session)
        bad_session.__aexit__ = AsyncMock(return_value=False)
        bad_session.execute.side_effect = ConnectionError("DB down")
        app.state.session_factory = MagicMock(return_value=bad_session)

        resp = await client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "unhealthy"
        assert "DB down" in body["database"]
