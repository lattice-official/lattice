"""POST /calculate endpoint."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from lattice_engine.api.dependencies import get_engine
from lattice_engine.api.schemas import CalculateRequest
from lattice_engine.core.errors import DataNotFoundError
from lattice_engine.dag.errors import (
    CycleDetectedError,
    MissingParameterError,
    ResolutionError,
    UnknownCalculationError,
)
from lattice_engine.execution.engine import ExecutionEngine
from lattice_engine.execution.errors import (
    ComputationError,
    CoreDataFetchError,
    InputGatherError,
    StaleDataError,
)
from lattice_engine.workers.models import (
    WorkerError,
    WorkerPoolExhaustedError,
    WorkerTimeoutError,
)

logger = logging.getLogger("lattice.api")

router = APIRouter(tags=["calculate"])


@router.post("/calculate")
async def calculate(
    request: CalculateRequest,
    engine: ExecutionEngine = Depends(get_engine),
) -> dict[str, Any]:
    try:
        result = await engine.execute(
            calc_name=request.calc,
            params=request.params,
            start_date=request.date_range.start,
            end_date=request.date_range.end,
            mode=request.mode,
        )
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
    except ResolutionError as e:
        raise HTTPException(
            status_code=400,
            detail={"error": "resolution_error", "message": str(e)},
        ) from e
    except StaleDataError as e:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "stale_data",
                "source": e.source,
                "message": str(e),
            },
        ) from e
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_mode", "message": str(e)},
        ) from e
    except DataNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail={"error": "data_not_found", "message": str(e)},
        ) from e
    except ComputationError as e:
        detail: dict[str, Any] = {
            "error": "computation_error",
            "message": str(e),
        }
        if e.compute_error and e.compute_error.traceback:
            detail["traceback"] = e.compute_error.traceback
        raise HTTPException(status_code=500, detail=detail) from e
    except CoreDataFetchError as e:
        raise HTTPException(
            status_code=502,
            detail={"error": "core_data_error", "message": str(e)},
        ) from e
    except WorkerPoolExhaustedError as e:
        raise HTTPException(
            status_code=503,
            detail={"error": "worker_unavailable", "message": str(e)},
        ) from e
    except WorkerTimeoutError as e:
        raise HTTPException(
            status_code=504,
            detail={"error": "worker_timeout", "message": str(e)},
        ) from e
    except WorkerError as e:
        raise HTTPException(
            status_code=503,
            detail={"error": "worker_error", "message": str(e)},
        ) from e
    except InputGatherError as e:
        raise HTTPException(
            status_code=500,
            detail={"error": "input_error", "message": str(e)},
        ) from e
    except Exception as e:
        logger.exception("Unexpected error in /calculate")
        raise HTTPException(
            status_code=500,
            detail={"error": "internal_error", "message": str(e)},
        ) from e

    return result.to_dict()
