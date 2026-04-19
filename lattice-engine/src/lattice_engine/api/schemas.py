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
    as_of: date | None = None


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
    knowledge_date: date | None = None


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
    next_expected_release: str | None = None
    latest_actual_release: str | None = None
    days_since_last_release: int | None = None


class DataStatusResponse(BaseModel):
    sources: list[SourceStatus]


# ---------------------------------------------------------------------------
# Cache management (Step 15 folded into Step 16)
# ---------------------------------------------------------------------------


class CacheStatusResponse(BaseModel):
    cached: bool
    calc: str
    params: dict[str, Any]
    as_of: str | None = None
    immutable: bool = False
    coverage: dict[str, Any] | None = None


class CacheInvalidateRequest(BaseModel):
    calc: str
    params: dict[str, Any] = {}
    start_date: date | None = None
    end_date: date | None = None
    as_of: date | None = None

    @model_validator(mode="after")
    def _range_consistent(self) -> CacheInvalidateRequest:
        if (self.start_date is None) != (self.end_date is None):
            raise ValueError(
                "start_date and end_date must both be provided, or both omitted"
            )
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("start_date must be <= end_date")
        return self


class CacheInvalidateResponse(BaseModel):
    status: str
    deleted_points: int


# ---------------------------------------------------------------------------
# Vintage compare
# ---------------------------------------------------------------------------


class CompareRequest(BaseModel):
    calc: str
    params: dict[str, Any] = {}
    date_range: DateRange
    as_of_a: date
    as_of_b: date


class CompareSummary(BaseModel):
    dates_compared: int
    dates_only_in_a: int
    dates_only_in_b: int
    max_abs_delta: float
    mean_abs_delta: float


class CompareResponse(BaseModel):
    calc: str
    params: dict[str, Any]
    as_of_a: str
    as_of_b: str
    series_a: dict[str, float]
    series_b: dict[str, float]
    delta: dict[str, float]
    summary: CompareSummary
