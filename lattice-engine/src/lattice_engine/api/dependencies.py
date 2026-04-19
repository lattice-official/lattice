"""FastAPI dependency injection helpers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from zoneinfo import ZoneInfo

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from lattice_engine.batch.runner import BatchRunner
from lattice_engine.cache.revision_log import RevisionLog
from lattice_engine.cache.store import CacheStore
from lattice_engine.cache.watermark import WatermarkStore
from lattice_engine.calendars import CalendarRegistry
from lattice_engine.catalog.service import CatalogService
from lattice_engine.releases.service import ReleaseCalendarService
from lattice_engine.core.injection import DataInjectionService
from lattice_engine.core.registry import CoreDataRegistry
from lattice_engine.dag.resolver import DAGResolver
from lattice_engine.execution.engine import ExecutionEngine
from lattice_engine.registry.registry import FunctionRegistry
from lattice_engine.workers.manager import WorkerManager


def get_engine(request: Request) -> ExecutionEngine:
    return request.app.state.engine


def get_registry(request: Request) -> FunctionRegistry:
    return request.app.state.registry


def get_worker_manager(request: Request) -> WorkerManager:
    return request.app.state.worker_manager


def get_dag_resolver(request: Request) -> DAGResolver:
    return request.app.state.dag_resolver


def get_injection_service(request: Request) -> DataInjectionService:
    return request.app.state.injection_service


def get_cache_store(request: Request) -> CacheStore:
    return request.app.state.cache


def get_watermark_store(request: Request) -> WatermarkStore:
    return request.app.state.watermark_store


def get_revision_log(request: Request) -> RevisionLog:
    return request.app.state.revision_log


def get_core_data_registry(request: Request) -> CoreDataRegistry:
    # Engine exposes the registry via its constructor arg, which app.py
    # stores on ``app.state.core_data``. Preserve that access path.
    return request.app.state.core_data


def get_catalog_service(request: Request) -> CatalogService:
    return request.app.state.catalog_service


def get_batch_runner(request: Request) -> BatchRunner:
    return request.app.state.batch_runner


def get_market_timezone(request: Request) -> ZoneInfo:
    return request.app.state.market_timezone


def get_calendar_registry(request: Request) -> CalendarRegistry:
    return request.app.state.calendar_registry


def get_release_service(request: Request) -> ReleaseCalendarService | None:
    """Return the release calendar service when one is wired.

    Test apps and older deployments may run without a release service;
    endpoints that depend on it should handle ``None`` gracefully.
    """
    return getattr(request.app.state, "release_service", None)


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Per-request DB session backed by the app's session factory."""
    session_factory = request.app.state.session_factory
    async with session_factory() as session:
        yield session
