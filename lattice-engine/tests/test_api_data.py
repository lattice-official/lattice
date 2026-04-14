"""Tier 1 tests for /data/* endpoints — mock service, HTTP contract only."""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from lattice_engine.api.routes.data import router
from lattice_engine.core.errors import InvalidSourceError
from lattice_engine.core.injection import BatchValidationError, DataInjectionService

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_app(service_mock: AsyncMock) -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    app.state.injection_service = service_mock
    return app


@pytest.fixture()
def service_mock() -> AsyncMock:
    mock = AsyncMock(spec=DataInjectionService)
    mock.inject_eod = AsyncMock(return_value=None)
    mock.inject_live = AsyncMock(return_value=None)
    mock.inject_batch = AsyncMock(return_value=3)
    mock.get_status = AsyncMock(return_value={
        "sources": [
            {
                "name": "market_data:usd_10y",
                "last_eod_date": "2026-04-01",
                "last_eod_value": 4.25,
                "live": None,
            }
        ]
    })
    return mock


@pytest.fixture()
def client(service_mock) -> AsyncClient:
    app = _make_app(service_mock)
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


# ---------------------------------------------------------------------------
# POST /data/inject
# ---------------------------------------------------------------------------


class TestInjectEndpoint:
    @pytest.mark.asyncio
    async def test_inject_eod_success(self, client, service_mock) -> None:
        resp = await client.post("/data/inject", json={
            "source": "market_data:usd_10y",
            "date": "2026-04-01",
            "value": 4.25,
            "type": "eod",
        })
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["source"] == "market_data:usd_10y"
        assert body["type"] == "eod"
        service_mock.inject_eod.assert_awaited_once_with(
            "market_data:usd_10y", date(2026, 4, 1), 4.25
        )

    @pytest.mark.asyncio
    async def test_inject_live_success(self, client, service_mock) -> None:
        resp = await client.post("/data/inject", json={
            "source": "market_data:usd_10y",
            "date": "2026-04-01",
            "value": 4.27,
            "type": "live",
        })
        assert resp.status_code == 200
        assert resp.json()["type"] == "live"
        service_mock.inject_live.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_inject_invalid_source_returns_400(
        self, client, service_mock
    ) -> None:
        service_mock.inject_eod.side_effect = InvalidSourceError("Unknown")
        resp = await client.post("/data/inject", json={
            "source": "bad_prefix:foo",
            "date": "2026-04-01",
            "value": 1.0,
            "type": "eod",
        })
        assert resp.status_code == 400
        assert resp.json()["detail"]["error"] == "invalid_source"

    @pytest.mark.asyncio
    async def test_inject_invalid_type_returns_422(self, client) -> None:
        resp = await client.post("/data/inject", json={
            "source": "market_data:usd_10y",
            "date": "2026-04-01",
            "value": 1.0,
            "type": "invalid",
        })
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_inject_missing_fields_returns_422(self, client) -> None:
        resp = await client.post("/data/inject", json={"source": "x"})
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# POST /data/inject/batch
# ---------------------------------------------------------------------------


class TestInjectBatchEndpoint:
    @pytest.mark.asyncio
    async def test_batch_success(self, client, service_mock) -> None:
        resp = await client.post("/data/inject/batch", json={
            "points": [
                {"source": "market_data:a", "date": "2026-04-01", "value": 1.0, "type": "eod"},
                {"source": "market_data:b", "date": "2026-04-01", "value": 2.0, "type": "live"},
            ]
        })
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["count"] == 3  # from mock
        service_mock.inject_batch.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_batch_validation_failure_returns_400(
        self, client, service_mock
    ) -> None:
        service_mock.inject_batch.side_effect = BatchValidationError(
            errors=[{"index": 1, "source": "bad:x", "message": "Unknown"}]
        )
        resp = await client.post("/data/inject/batch", json={
            "points": [
                {"source": "market_data:a", "date": "2026-04-01", "value": 1.0, "type": "eod"},
                {"source": "bad:x", "date": "2026-04-01", "value": 2.0, "type": "eod"},
            ]
        })
        assert resp.status_code == 400
        detail = resp.json()["detail"]
        assert detail["error"] == "batch_validation_failed"
        assert len(detail["errors"]) == 1

    @pytest.mark.asyncio
    async def test_batch_empty_returns_422(self, client) -> None:
        resp = await client.post("/data/inject/batch", json={"points": []})
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_batch_exceeds_max_size_returns_422(self, client) -> None:
        points = [
            {"source": "market_data:x", "date": "2026-04-01", "value": 1.0, "type": "eod"}
        ] * 10_001
        resp = await client.post("/data/inject/batch", json={"points": points})
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# GET /data/status
# ---------------------------------------------------------------------------


class TestDataStatusEndpoint:
    @pytest.mark.asyncio
    async def test_status_all(self, client, service_mock) -> None:
        resp = await client.get("/data/status")
        assert resp.status_code == 200
        body = resp.json()
        assert "sources" in body
        assert len(body["sources"]) == 1
        service_mock.get_status.assert_awaited_once_with(None)

    @pytest.mark.asyncio
    async def test_status_filtered(self, client, service_mock) -> None:
        resp = await client.get("/data/status", params={"source": "market_data:usd_10y"})
        assert resp.status_code == 200
        service_mock.get_status.assert_awaited_once_with("market_data:usd_10y")
