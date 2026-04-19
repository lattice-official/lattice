"""REST surface for /catalog/* — happy paths + error mappings."""

from __future__ import annotations

import httpx
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport

from lattice_engine.api.routes.catalog import router as catalog_router
from lattice_engine.catalog.service import CatalogService


@pytest_asyncio.fixture
async def client(catalog_service: CatalogService):
    app = FastAPI()
    app.include_router(catalog_router)
    app.state.catalog_service = catalog_service
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _payload(symbol: str, **overrides) -> dict:
    body = {
        "symbol": symbol,
        "kind": "derived",
        "calc": "rolling_mean",
        "params": {"source": "market_data:rate", "window": 20},
        "country": "US",
        "concept": "RATE",
        "frequency": "D",
    }
    body.update(overrides)
    return body


class TestCreate:
    async def test_201_round_trip(self, client: httpx.AsyncClient) -> None:
        r = await client.post("/catalog/entries", json=_payload("a"))
        assert r.status_code == 201
        body = r.json()
        assert body["symbol"] == "a"
        assert body["batch_enabled"] is False

    async def test_pydantic_400(self, client: httpx.AsyncClient) -> None:
        bad = _payload("a", kind="raw", source="s")  # raw + calc/params -> rejected
        r = await client.post("/catalog/entries", json=bad)
        assert r.status_code == 422

    async def test_duplicate_symbol_409(self, client: httpx.AsyncClient) -> None:
        await client.post("/catalog/entries", json=_payload("a"))
        r = await client.post("/catalog/entries", json=_payload("a"))
        assert r.status_code == 409
        assert r.json()["detail"]["error"] == "duplicate_symbol"

    async def test_two_canonical_400(self, client: httpx.AsyncClient) -> None:
        await client.post("/catalog/entries", json=_payload("a", canonical=True))
        r = await client.post(
            "/catalog/entries", json=_payload("b", canonical=True),
        )
        assert r.status_code == 400
        assert r.json()["detail"]["error"] == "invalid_catalog_entry"


class TestRead:
    async def test_get_by_id(self, client: httpx.AsyncClient) -> None:
        created = (await client.post("/catalog/entries", json=_payload("a"))).json()
        r = await client.get(f"/catalog/entries/{created['id']}")
        assert r.status_code == 200
        assert r.json()["symbol"] == "a"

    async def test_get_by_symbol(self, client: httpx.AsyncClient) -> None:
        await client.post("/catalog/entries", json=_payload("US.RATE.MEAN"))
        r = await client.get("/catalog/symbols/US.RATE.MEAN")
        assert r.status_code == 200

    async def test_404_unknown_id(self, client: httpx.AsyncClient) -> None:
        import uuid
        r = await client.get(f"/catalog/entries/{uuid.uuid4()}")
        assert r.status_code == 404

    async def test_404_unknown_symbol(self, client: httpx.AsyncClient) -> None:
        r = await client.get("/catalog/symbols/nope")
        assert r.status_code == 404

    async def test_list_all(self, client: httpx.AsyncClient) -> None:
        await client.post("/catalog/entries", json=_payload("a"))
        await client.post(
            "/catalog/entries",
            json=_payload("b", concept="OTHER"),
        )
        r = await client.get("/catalog/entries")
        assert r.status_code == 200
        assert {e["symbol"] for e in r.json()} == {"a", "b"}

    async def test_list_filter_by_batch_enabled(
        self, client: httpx.AsyncClient
    ) -> None:
        await client.post(
            "/catalog/entries",
            json=_payload(
                "on", batch_enabled=True, batch_history_depth=30,
            ),
        )
        await client.post(
            "/catalog/entries",
            json=_payload("off", concept="OTHER"),
        )
        r = await client.get("/catalog/entries", params={"batch_enabled": True})
        assert r.status_code == 200
        assert [e["symbol"] for e in r.json()] == ["on"]


class TestPatch:
    async def test_enable_batch(self, client: httpx.AsyncClient) -> None:
        created = (
            await client.post("/catalog/entries", json=_payload("a"))
        ).json()
        r = await client.patch(
            f"/catalog/entries/{created['id']}",
            json={"batch_enabled": True, "batch_history_depth": 365},
        )
        assert r.status_code == 200
        assert r.json()["batch_enabled"] is True

    async def test_patch_unknown_404(self, client: httpx.AsyncClient) -> None:
        import uuid
        r = await client.patch(
            f"/catalog/entries/{uuid.uuid4()}", json={"description": "x"},
        )
        assert r.status_code == 404


class TestDelete:
    async def test_delete_204(self, client: httpx.AsyncClient) -> None:
        created = (
            await client.post("/catalog/entries", json=_payload("a"))
        ).json()
        r = await client.delete(f"/catalog/entries/{created['id']}")
        assert r.status_code == 204
        r2 = await client.get(f"/catalog/entries/{created['id']}")
        assert r2.status_code == 404
