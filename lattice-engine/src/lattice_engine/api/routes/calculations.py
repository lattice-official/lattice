"""GET /calculations and GET /calculations/{name}/graph endpoints."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from lattice_engine.api.dependencies import get_dag_resolver, get_registry
from lattice_engine.dag.errors import (
    CycleDetectedError,
    MissingParameterError,
    UnknownCalculationError,
)
from lattice_engine.dag.models import dag_to_dict
from lattice_engine.dag.resolver import DAGResolver
from lattice_engine.registry.registry import FunctionRegistry

router = APIRouter(tags=["calculations"])


@router.get("/calculations")
async def list_calculations(
    registry: FunctionRegistry = Depends(get_registry),
) -> dict[str, Any]:
    return {
        "calculations": [entry.to_dict() for entry in registry.list_all()]
    }


@router.get("/calculations/{name}/graph")
async def get_graph(
    name: str,
    start: date = Query(...),
    end: date = Query(...),
    params: str | None = Query(None, description="JSON-encoded params dict"),
    dag_resolver: DAGResolver = Depends(get_dag_resolver),
) -> dict[str, Any]:
    parsed_params = json.loads(params) if params else {}
    try:
        dag = dag_resolver.resolve(name, parsed_params, start, end)
    except UnknownCalculationError as e:
        raise HTTPException(
            status_code=404,
            detail={"error": "unknown_calculation", "message": str(e)},
        ) from e
    except MissingParameterError as e:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "missing_parameter",
                "message": str(e),
                "param_name": e.param_name,
            },
        ) from e
    except CycleDetectedError as e:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "cycle_detected",
                "message": str(e),
                "path": e.cycle_path,
            },
        ) from e

    return dag_to_dict(dag)
