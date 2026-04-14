"""Pydantic request/response models for the Lattice API."""

from __future__ import annotations

from datetime import date
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, field_validator, model_validator


class DateRange(BaseModel):
    start: date
    end: date

    @model_validator(mode="after")
    def _start_before_end(self) -> DateRange:
        if self.start > self.end:
            msg = f"start ({self.start}) must be <= end ({self.end})"
            raise ValueError(msg)
        return self


class CalculateRequest(BaseModel):
    calc: str
    params: dict[str, Any] = {}
    date_range: DateRange
    mode: Literal["eod", "live"] = "eod"


class WorkerRestartRequest(BaseModel):
    calc_pack: str


class ErrorDetail(BaseModel):
    error: str
    message: str
    path: list[str] | None = None
    param_name: str | None = None
    traceback: str | None = None


# ---------------------------------------------------------------------------
# Data injection
# ---------------------------------------------------------------------------


class InjectRequest(BaseModel):
    source: str
    date: date
    value: float
    type: Literal["eod", "live"]


class InjectBatchRequest(BaseModel):
    points: list[InjectRequest]

    MAX_BATCH_SIZE: ClassVar[int] = 10_000

    @field_validator("points")
    @classmethod
    def _validate_size(cls, v: list[InjectRequest]) -> list[InjectRequest]:
        if not v:
            raise ValueError("points must not be empty")
        if len(v) > cls.MAX_BATCH_SIZE:
            raise ValueError(
                f"batch size {len(v)} exceeds maximum of {cls.MAX_BATCH_SIZE}"
            )
        return v


class InjectResponse(BaseModel):
    status: str
    source: str
    date: str
    type: str


class InjectBatchResponse(BaseModel):
    status: str
    count: int


class LiveStatus(BaseModel):
    date: str
    value: float
    injected_at: str
    age_seconds: int
    stale: bool


class SourceStatus(BaseModel):
    name: str
    last_eod_date: str | None
    last_eod_value: float | None
    live: LiveStatus | None


class DataStatusResponse(BaseModel):
    sources: list[SourceStatus]
