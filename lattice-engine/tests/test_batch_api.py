"""REST surface for /manifest and /batch/trigger."""

from __future__ import annotations

from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport

from lattice_engine.api.routes.batch import router as batch_router
from lattice_engine.batch.runner import BatchRunner
from lattice_engine.catalog.models import CatalogEntryCreate
from lattice_engine.catalog.service import CatalogService
from lattice_engine.execution.engine import ExecutionEngine
from lattice_engine.execution.models import ExecutionMetadata, ExecutionResult


NY = ZoneInfo("America/New_York")


def _success_result() -> ExecutionResult:
    idx = pd.bdate_range(end="2026-04-19", periods=20)
    metadata = ExecutionMetadata(
        total_time_ms=5.0, dag_nodes=2, cache_hit_nodes=2,
        computed_nodes=0, total_dispatches=0, node_details=[],
        calc_pack="test-pack",
    )
    return ExecutionResult(data=pd.Series(1.0, index=idx, dtype=float), metadata=metadata)


def _payload(symbol: str, **overrides) -> CatalogEntryCreate:
    body: dict = dict(
        symbol=symbol,
        kind="derived",
        calc="rolling_mean",
        params={"source": "market_data:rate", "window": 20},
        country="US",
        concept=f"RATE_{symbol}",
        frequency="D",
        batch_enabled=True,
        batch_history_depth=30,
    )
    body.update(overrides)
    return CatalogEntryCreate(**body)


@pytest_asyncio.fixture
async def app(catalog_service: CatalogService):
    engine = AsyncMock(spec=ExecutionEngine)
    engine.execute = AsyncMock(return_value=_success_result())
    runner = BatchRunner(engine, catalog_service, market_timezone=NY)
    app = FastAPI()
    app.include_router(batch_router)
    app.state.catalog_service = catalog_service
    app.state.batch_runner = runner
    app.state.market_timezone = NY
    return app


@pytest_asyncio.fixture
async def client(app):
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


class TestManifest:
    async def test_lists_only_batch_enabled(
        self, client: httpx.AsyncClient, catalog_service: CatalogService
    ) -> None:
        await catalog_service.create(_payload("on"))
        await catalog_service.create(
            _payload("off", batch_enabled=False, batch_history_depth=None),
        )
        r = await client.get("/manifest")
        assert r.status_code == 200
        body = r.json()
        assert [e["symbol"] for e in body["entries"]] == ["on"]
        assert body["market_timezone"] == "America/New_York"
        assert "engine_now" in body

    async def test_includes_last_run_status(
        self, client: httpx.AsyncClient, catalog_service: CatalogService
    ) -> None:
        await catalog_service.create(_payload("a"))
        await client.post("/batch/trigger")
        r = await client.get("/manifest")
        entry = r.json()["entries"][0]
        assert entry["last_batch_run_status"] == "success"
        assert entry["last_batch_run_at"] is not None


class TestTriggerAll:
    async def test_runs_all_batch_enabled(
        self, client: httpx.AsyncClient, catalog_service: CatalogService
    ) -> None:
        await catalog_service.create(_payload("a"))
        await catalog_service.create(_payload("b"))
        r = await client.post("/batch/trigger", json={})
        assert r.status_code == 200
        report = r.json()["report"]
        assert report["entry_count"] == 2
        assert report["success_count"] == 2

    async def test_empty_body_is_run_all(
        self, client: httpx.AsyncClient, catalog_service: CatalogService
    ) -> None:
        await catalog_service.create(_payload("a"))
        r = await client.post("/batch/trigger")
        assert r.status_code == 200
        assert r.json()["report"]["entry_count"] == 1


class TestTriggerBySymbol:
    async def test_runs_specified_symbol(
        self, client: httpx.AsyncClient, catalog_service: CatalogService
    ) -> None:
        await catalog_service.create(_payload("a"))
        await catalog_service.create(_payload("b"))
        r = await client.post("/batch/trigger", json={"symbol": "a"})
        assert r.status_code == 200
        report = r.json()["report"]
        assert [e["symbol"] for e in report["entries"]] == ["a"]

    async def test_unknown_symbol_404(self, client: httpx.AsyncClient) -> None:
        r = await client.post("/batch/trigger", json={"symbol": "nope"})
        assert r.status_code == 404

    async def test_disabled_symbol_400(
        self, client: httpx.AsyncClient, catalog_service: CatalogService
    ) -> None:
        await catalog_service.create(
            _payload("off", batch_enabled=False, batch_history_depth=None),
        )
        r = await client.post("/batch/trigger", json={"symbol": "off"})
        assert r.status_code == 400


class TestTriggerByCalc:
    async def test_filters_by_calc(
        self, client: httpx.AsyncClient, catalog_service: CatalogService
    ) -> None:
        await catalog_service.create(_payload("a", calc="rolling_mean"))
        await catalog_service.create(_payload("b", calc="rolling_std"))
        r = await client.post("/batch/trigger", json={"calc": "rolling_std"})
        assert r.status_code == 200
        report = r.json()["report"]
        assert {e["symbol"] for e in report["entries"]} == {"b"}


class TestTriggerValidation:
    async def test_symbol_and_calc_together_400(
        self, client: httpx.AsyncClient
    ) -> None:
        r = await client.post(
            "/batch/trigger", json={"symbol": "a", "calc": "x"},
        )
        assert r.status_code == 400
        assert r.json()["detail"]["error"] == "invalid_trigger"
