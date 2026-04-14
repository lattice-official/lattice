"""Tier 1 tests for GET /calculations and GET /calculations/{name}/graph."""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi import FastAPI
from httpx import ASGITransport

from lattice_engine.api.routes.calculations import router
from lattice_engine.dag.errors import MissingParameterError, UnknownCalculationError
from lattice_engine.dag.models import DAGEdge, DAGNode, ResolvedDAG
from lattice_engine.registry.models import (
    CalculationEntry,
    DependencySpec,
    ParameterSpec,
    ParamRef,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_registry() -> MagicMock:
    entries = [
        CalculationEntry(
            name="rolling_mean",
            description="Rolling arithmetic mean",
            lookback=None,
            lookback_param="window",
            dependencies={"data": DependencySpec(source=ParamRef("source"), params={})},
            parameters={
                "source": ParameterSpec(type="string", required=True),
                "window": ParameterSpec(type="int", required=True),
            },
            calc_pack="lattice-transforms",
        ),
        CalculationEntry(
            name="realized_vol",
            description="Annualized realized volatility",
            lookback=252,
            lookback_param=None,
            dependencies={
                "rates": DependencySpec(source="market_data:aapl_close", params={})
            },
            parameters={},
            calc_pack="test-pack",
        ),
    ]
    mock = MagicMock()
    mock.list_all.return_value = entries
    return mock


def _make_dag_resolver() -> MagicMock:
    mock = MagicMock()
    node = DAGNode(
        id="rolling_mean:abc123",
        calc_name="rolling_mean",
        resolved_params={"source": "market_data:x", "window": 20},
        params_hash="abc123",
        calc_pack="lattice-transforms",
        lookback=20,
        is_core_data=False,
        input_range=(date(2024, 12, 1), date(2025, 6, 30)),
        output_range=(date(2025, 1, 1), date(2025, 6, 30)),
    )
    core_node = DAGNode(
        id="market_data:x:def456",
        calc_name="market_data:x",
        resolved_params={},
        params_hash="def456",
        calc_pack="__core__",
        lookback=0,
        is_core_data=True,
        input_range=(date(2024, 12, 1), date(2025, 6, 30)),
        output_range=(date(2024, 12, 1), date(2025, 6, 30)),
    )
    dag = ResolvedDAG(
        nodes={node.id: node, core_node.id: core_node},
        edges=[DAGEdge(parent_id=node.id, child_id=core_node.id, arg_name="data")],
        execution_order=[core_node.id, node.id],
        root_node_id=node.id,
    )
    mock.resolve.return_value = dag
    return mock


@pytest.fixture()
async def client():
    app = FastAPI()
    app.include_router(router)
    app.state.registry = _make_registry()
    app.state.dag_resolver = _make_dag_resolver()
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# ---------------------------------------------------------------------------
# GET /calculations
# ---------------------------------------------------------------------------


class TestListCalculations:
    async def test_returns_all_calculations(self, client: httpx.AsyncClient):
        resp = await client.get("/calculations")
        assert resp.status_code == 200
        calcs = resp.json()["calculations"]
        assert len(calcs) == 2
        names = {c["name"] for c in calcs}
        assert "rolling_mean" in names
        assert "realized_vol" in names

    async def test_calculation_structure(self, client: httpx.AsyncClient):
        resp = await client.get("/calculations")
        calc = next(c for c in resp.json()["calculations"] if c["name"] == "rolling_mean")
        assert calc["calc_pack"] == "lattice-transforms"
        assert calc["lookback_param"] == "window"
        assert "source" in calc["parameters"]
        assert calc["parameters"]["source"]["type"] == "string"
        assert "data" in calc["dependencies"]


# ---------------------------------------------------------------------------
# GET /calculations/{name}/graph
# ---------------------------------------------------------------------------


class TestGetGraph:
    async def test_returns_dag(self, client: httpx.AsyncClient):
        resp = await client.get(
            "/calculations/rolling_mean/graph",
            params={
                "params": '{"source": "market_data:x", "window": 20}',
                "start": "2025-01-01",
                "end": "2025-06-30",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "nodes" in body
        assert "edges" in body
        assert "execution_order" in body
        assert len(body["nodes"]) == 2
        assert len(body["edges"]) == 1

    async def test_unknown_calc_404(self, client: httpx.AsyncClient):
        app = client._transport.app  # type: ignore[attr-defined]
        app.state.dag_resolver.resolve.side_effect = UnknownCalculationError("nope")
        resp = await client.get(
            "/calculations/nope/graph",
            params={"start": "2025-01-01", "end": "2025-06-30"},
        )
        assert resp.status_code == 404
        assert resp.json()["detail"]["error"] == "unknown_calculation"

    async def test_missing_param_400(self, client: httpx.AsyncClient):
        app = client._transport.app  # type: ignore[attr-defined]
        app.state.dag_resolver.resolve.side_effect = MissingParameterError(
            "window", "rolling_mean"
        )
        resp = await client.get(
            "/calculations/rolling_mean/graph",
            params={"start": "2025-01-01", "end": "2025-06-30"},
        )
        assert resp.status_code == 400
        assert resp.json()["detail"]["error"] == "missing_parameter"

    async def test_empty_params_default(self, client: httpx.AsyncClient):
        """When params query is omitted, resolver gets empty dict."""
        resp = await client.get(
            "/calculations/rolling_mean/graph",
            params={"start": "2025-01-01", "end": "2025-06-30"},
        )
        assert resp.status_code == 200
        app = client._transport.app  # type: ignore[attr-defined]
        call_args = app.state.dag_resolver.resolve.call_args
        assert call_args[0][1] == {}  # params dict
