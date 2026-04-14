"""Tier 1 tests for POST /calculate — mock engine, HTTP contract only."""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock

import httpx
import pandas as pd
import pytest
from fastapi import FastAPI
from httpx import ASGITransport

from lattice_engine.api.routes.calculate import router
from lattice_engine.core.errors import DataNotFoundError
from lattice_engine.dag.errors import (
    CycleDetectedError,
    MissingParameterError,
    UnknownCalculationError,
)
from lattice_engine.execution.errors import ComputationError, CoreDataFetchError
from lattice_engine.execution.models import ExecutionMetadata, ExecutionResult
from lattice_engine.workers.models import ComputeError, WorkerPoolExhaustedError

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_result() -> ExecutionResult:
    idx = pd.bdate_range("2025-01-02", periods=5)
    data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=idx)
    metadata = ExecutionMetadata(
        total_time_ms=42.0,
        dag_nodes=2,
        cache_hit_nodes=1,
        computed_nodes=1,
        total_dispatches=1,
        node_details=[],
        calc_pack="test-pack",
        computed_dates=[date(2025, 1, 2)],
        cached_dates=[date(2025, 1, 3)],
    )
    return ExecutionResult(data=data, metadata=metadata)


def _make_app(engine_mock: AsyncMock) -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    app.state.engine = engine_mock
    return app


@pytest.fixture()
def engine_mock() -> AsyncMock:
    mock = AsyncMock()
    mock.execute = AsyncMock(return_value=_make_result())
    return mock


@pytest.fixture()
async def client(engine_mock: AsyncMock):
    app = _make_app(engine_mock)
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


VALID_BODY = {
    "calc": "rolling_mean",
    "params": {"source": "market_data:x", "window": 20},
    "date_range": {"start": "2025-01-01", "end": "2025-12-31"},
}


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


class TestCalculateSuccess:
    async def test_returns_200_with_data_and_metadata(self, client: httpx.AsyncClient):
        resp = await client.post("/calculate", json=VALID_BODY)
        assert resp.status_code == 200
        body = resp.json()
        assert "data" in body
        assert "metadata" in body
        assert isinstance(body["data"], dict)
        assert body["metadata"]["dag_nodes"] == 2
        assert body["metadata"]["calc_pack"] == "test-pack"
        assert isinstance(body["metadata"]["computed_dates"], list)
        assert isinstance(body["metadata"]["cached_dates"], list)

    async def test_passes_params_to_engine(
        self, client: httpx.AsyncClient, engine_mock: AsyncMock
    ):
        await client.post("/calculate", json=VALID_BODY)
        engine_mock.execute.assert_called_once_with(
            calc_name="rolling_mean",
            params={"source": "market_data:x", "window": 20},
            start_date=date(2025, 1, 1),
            end_date=date(2025, 12, 31),
            mode="eod",
        )

    async def test_nested_params_pass_through(
        self, client: httpx.AsyncClient, engine_mock: AsyncMock
    ):
        body = {
            "calc": "zscore",
            "params": {
                "source": {"calc": "rolling_std", "params": {"source": "x", "window": 20}},
                "window": 60,
            },
            "date_range": {"start": "2025-01-01", "end": "2025-06-30"},
        }
        await client.post("/calculate", json=body)
        call_kwargs = engine_mock.execute.call_args.kwargs
        assert call_kwargs["params"]["source"]["calc"] == "rolling_std"


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestCalculateErrors:
    async def test_unknown_calculation_404(self, client: httpx.AsyncClient, engine_mock):
        engine_mock.execute.side_effect = UnknownCalculationError("nonexistent")
        resp = await client.post("/calculate", json=VALID_BODY)
        assert resp.status_code == 404
        assert resp.json()["detail"]["error"] == "unknown_calculation"

    async def test_missing_parameter_400(self, client: httpx.AsyncClient, engine_mock):
        engine_mock.execute.side_effect = MissingParameterError("window", "rolling_mean")
        resp = await client.post("/calculate", json=VALID_BODY)
        assert resp.status_code == 400
        detail = resp.json()["detail"]
        assert detail["error"] == "missing_parameter"
        assert detail["param_name"] == "window"

    async def test_cycle_detected_400(self, client: httpx.AsyncClient, engine_mock):
        engine_mock.execute.side_effect = CycleDetectedError(["a", "b", "a"])
        resp = await client.post("/calculate", json=VALID_BODY)
        assert resp.status_code == 400
        detail = resp.json()["detail"]
        assert detail["error"] == "cycle_detected"
        assert detail["path"] == ["a", "b", "a"]

    async def test_invalid_mode_400(self, client: httpx.AsyncClient, engine_mock):
        engine_mock.execute.side_effect = ValueError("Only 'eod' mode is supported")
        body = {**VALID_BODY, "mode": "live"}
        resp = await client.post("/calculate", json=body)
        assert resp.status_code == 400
        assert resp.json()["detail"]["error"] == "invalid_mode"

    async def test_data_not_found_404(self, client: httpx.AsyncClient, engine_mock):
        engine_mock.execute.side_effect = DataNotFoundError("unknown source")
        resp = await client.post("/calculate", json=VALID_BODY)
        assert resp.status_code == 404
        assert resp.json()["detail"]["error"] == "data_not_found"

    async def test_computation_error_500(self, client: httpx.AsyncClient, engine_mock):
        err = ComputationError(
            node_id="n1", calc_name="calc",
            error=ComputeError(
                error_type="ValueError", message="bad", traceback="Traceback..."
            ),
        )
        engine_mock.execute.side_effect = err
        resp = await client.post("/calculate", json=VALID_BODY)
        assert resp.status_code == 500
        detail = resp.json()["detail"]
        assert detail["error"] == "computation_error"
        assert detail["traceback"] == "Traceback..."

    async def test_core_data_error_502(self, client: httpx.AsyncClient, engine_mock):
        engine_mock.execute.side_effect = CoreDataFetchError("src", RuntimeError("fail"))
        resp = await client.post("/calculate", json=VALID_BODY)
        assert resp.status_code == 502
        assert resp.json()["detail"]["error"] == "core_data_error"

    async def test_worker_unavailable_503(self, client: httpx.AsyncClient, engine_mock):
        engine_mock.execute.side_effect = WorkerPoolExhaustedError("no workers")
        resp = await client.post("/calculate", json=VALID_BODY)
        assert resp.status_code == 503
        assert resp.json()["detail"]["error"] == "worker_unavailable"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestCalculateValidation:
    async def test_missing_calc_field_422(self, client: httpx.AsyncClient):
        resp = await client.post("/calculate", json={
            "params": {},
            "date_range": {"start": "2025-01-01", "end": "2025-12-31"},
        })
        assert resp.status_code == 422

    async def test_invalid_date_range_422(self, client: httpx.AsyncClient):
        resp = await client.post("/calculate", json={
            "calc": "test",
            "date_range": {"start": "2025-12-31", "end": "2025-01-01"},
        })
        assert resp.status_code == 422
