"""Pydantic models for the catalog REST surface."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


_RawOrDerived = Literal["raw", "derived"]


class CatalogEntryCreate(BaseModel):
    """Payload for ``POST /catalog/entries``."""

    symbol: str = Field(..., min_length=1)
    kind: _RawOrDerived
    calc: str | None = None
    params: dict[str, Any] | None = None
    source: str | None = None

    country: str | None = None
    concept: str | None = None
    frequency: str | None = None
    unit: str | None = None
    canonical: bool = False
    tags: dict[str, Any] = Field(default_factory=dict)

    batch_enabled: bool = False
    batch_history_depth: int | None = Field(default=None, ge=1)
    batch_history_start: date | None = None
    batch_schedule_cron: str | None = None

    description: str | None = None

    @model_validator(mode="after")
    def _validate_shape(self) -> CatalogEntryCreate:
        # kind_fields: raw vs derived field discipline
        if self.kind == "raw":
            if self.source is None:
                raise ValueError("kind='raw' requires source")
            if self.calc is not None or self.params is not None:
                raise ValueError("kind='raw' must not set calc or params")
        else:  # derived
            if self.calc is None or self.params is None:
                raise ValueError("kind='derived' requires both calc and params")
            if self.source is not None:
                raise ValueError("kind='derived' must not set source")

        # batch_history_one_of
        if self.batch_history_depth is not None and self.batch_history_start is not None:
            raise ValueError(
                "specify at most one of batch_history_depth and batch_history_start"
            )

        # batch_enabled_needs_history
        if self.batch_enabled and (
            self.batch_history_depth is None and self.batch_history_start is None
        ):
            raise ValueError(
                "batch_enabled=true requires batch_history_depth or batch_history_start"
            )

        # raw_not_batch_enabled
        if self.batch_enabled and self.kind == "raw":
            raise ValueError("batch_enabled is only valid for kind='derived'")

        return self


class CatalogEntryUpdate(BaseModel):
    """Partial PATCH payload — only set fields are written."""

    model_config = ConfigDict(extra="forbid")

    symbol: str | None = None
    calc: str | None = None
    params: dict[str, Any] | None = None
    source: str | None = None

    country: str | None = None
    concept: str | None = None
    frequency: str | None = None
    unit: str | None = None
    canonical: bool | None = None
    tags: dict[str, Any] | None = None

    batch_enabled: bool | None = None
    batch_history_depth: int | None = Field(default=None, ge=1)
    batch_history_start: date | None = None
    batch_schedule_cron: str | None = None

    description: str | None = None


class CatalogEntryRead(BaseModel):
    """Response shape for any catalog read."""

    id: UUID
    symbol: str
    kind: _RawOrDerived
    calc: str | None
    params: dict[str, Any] | None
    source: str | None

    country: str | None
    concept: str | None
    frequency: str | None
    unit: str | None
    canonical: bool
    tags: dict[str, Any]

    batch_enabled: bool
    batch_history_depth: int | None
    batch_history_start: date | None
    batch_schedule_cron: str | None
    last_batch_run_at: datetime | None
    last_batch_run_status: str | None
    last_batch_run_error: str | None

    description: str | None
    created_at: datetime
    updated_at: datetime
