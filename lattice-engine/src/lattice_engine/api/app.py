"""FastAPI application with startup/shutdown lifecycle."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from datetime import date

from fastapi import FastAPI

from lattice_engine.api.routes.batch import router as batch_router
from lattice_engine.api.routes.cache import router as cache_router
from lattice_engine.api.routes.calculate import router as calculate_router
from lattice_engine.api.routes.calculations import router as calculations_router
from lattice_engine.api.routes.calendars import router as calendars_router
from lattice_engine.api.routes.catalog import router as catalog_router
from lattice_engine.api.routes.data import router as data_router
from lattice_engine.api.routes.health import router as health_router
from lattice_engine.api.routes.releases import router as releases_router
from lattice_engine.api.routes.workers import router as workers_router
from lattice_engine.batch.runner import BatchRunner
from lattice_engine.cache.database import create_db_engine, create_session_factory
from lattice_engine.cache.revision_log import RevisionLog
from lattice_engine.cache.store import CacheStore
from lattice_engine.cache.watermark import WatermarkStore
from lattice_engine.calendars import CalendarRegistry, DEFAULT_CALENDAR
from lattice_engine.catalog.service import CatalogService
from lattice_engine.releases.service import (
    ReleaseCalendarService,
    SourceReleaseConfig,
    parse_release_rule,
)
from lattice_engine.config import (
    LatticeConfig,
    load_calc_pack_configs,
    load_core_data_configs,
    load_live_data_config,
)
from lattice_engine.core.factory import create_registry as create_core_registry
from lattice_engine.core.injection import DataInjectionService
from lattice_engine.core.live_store import LiveDataStore
from lattice_engine.dag.resolver import DAGResolver
from lattice_engine.execution.context import LiveExecutionContext
from lattice_engine.execution.engine import ExecutionEngine
from lattice_engine.registry.registry import FunctionRegistry
from lattice_engine.workers.manager import WorkerManager

logger = logging.getLogger("lattice")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle."""
    config = LatticeConfig()
    config_path = Path(config.config_path)
    base_path = config_path.parent

    # Logging
    logging.basicConfig(
        level=getattr(logging, config.log_level.upper(), logging.INFO),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    # Database
    db_engine = create_db_engine(config.database_url)
    session_factory = create_session_factory(db_engine)
    cache = CacheStore(session_factory)

    # Vintage tracking: watermark store + revision log (Step 16).
    watermark_store = WatermarkStore(session_factory)
    await watermark_store.load()
    revision_log = RevisionLog(session_factory)

    # Function registry
    registry = FunctionRegistry()
    calc_pack_configs = load_calc_pack_configs(config_path)
    for pack in calc_pack_configs:
        manifest_path = (base_path / pack.path / "calc_manifest.yaml").resolve()
        registry.load_calc_pack(manifest_path, pack.name)
    registry.validate()

    # Core data providers (pass session_factory for DB-backed providers
    # such as ``builtin_vintage``).
    core_data_configs = load_core_data_configs(config_path)
    core_data = create_core_registry(core_data_configs, session_factory=session_factory)

    # Calendar registry (Step 18).  Load the default calendar over a wide
    # horizon so date math is stable for typical backtests.  Additional
    # calendars declared on core-data sources are loaded alongside.
    calendar_registry = CalendarRegistry(
        load_range_start=date(1990, 1, 1),
        load_range_end=date(2060, 12, 31),
    )
    async with session_factory() as session:
        configured_calendars = list(
            {cfg.calendar for cfg in core_data_configs if getattr(cfg, "calendar", None)}
            | {DEFAULT_CALENDAR}
        )
        await calendar_registry.load(session, configured_calendars)

    # DAG resolver
    dag_resolver = DAGResolver(registry, core_data, calendars=calendar_registry)

    # Worker manager
    worker_manager = WorkerManager(calc_pack_configs, registry, base_path)
    await worker_manager.start_all()

    # Live data store & injection service (with vintage wiring).
    live_store = LiveDataStore()
    injection_service = DataInjectionService(
        cache, live_store, core_data, watermark_store,
    )

    # Live execution context (staleness config + market timezone)
    live_data_cfg = load_live_data_config(config_path)
    live_ctx = LiveExecutionContext(
        live_store=live_store,  # same instance used by injection service
        staleness_manager=live_data_cfg.staleness_manager,
        market_timezone=live_data_cfg.market_timezone,
    )

    # Execution engine — with watermark + revision log for L4b staleness.
    engine = ExecutionEngine(
        cache, worker_manager, core_data, dag_resolver,
        live_ctx=live_ctx,
        watermark_store=watermark_store,
        revision_log=revision_log,
        calendars=calendar_registry,
    )

    # Release calendar (Step 18).  Build per-source configs from the YAML
    # entries so the service can derive expected release slots from the
    # declared cadence rules.
    release_configs: dict[str, SourceReleaseConfig] = {}
    for cfg in core_data_configs:
        cadence = (
            parse_release_rule(cfg.release_rule)
            if cfg.release_rule is not None
            else None
        )
        release_configs[cfg.prefix] = SourceReleaseConfig(
            source_prefix=cfg.prefix,
            frequency=cfg.frequency or "D",
            cadence=cadence,
            grace_period_bd=cfg.grace_period_bd or 0,
            calendar_name=cfg.calendar or DEFAULT_CALENDAR,
        )
    release_service = ReleaseCalendarService(
        session_factory, calendar_registry, release_configs,
    )

    # Catalog + batch runner (Step 14).
    catalog_service = CatalogService(session_factory)
    batch_runner = BatchRunner(
        engine, catalog_service, market_timezone=live_data_cfg.market_timezone,
    )

    # Store on app state for dependency injection
    app.state.engine = engine
    app.state.registry = registry
    app.state.worker_manager = worker_manager
    app.state.dag_resolver = dag_resolver
    app.state.injection_service = injection_service
    app.state.live_store = live_store
    app.state.db_engine = db_engine
    app.state.session_factory = session_factory
    app.state.cache = cache
    app.state.watermark_store = watermark_store
    app.state.revision_log = revision_log
    app.state.core_data = core_data
    app.state.catalog_service = catalog_service
    app.state.batch_runner = batch_runner
    app.state.calendar_registry = calendar_registry
    app.state.release_service = release_service
    app.state.market_timezone = live_data_cfg.market_timezone

    logger.info(
        "Lattice started: %d calc packs, %d calculations",
        len(registry.list_calc_packs()),
        len(registry.list_all()),
    )

    yield

    # Shutdown
    await worker_manager.shutdown()
    await db_engine.dispose()
    logger.info("Lattice shut down")


app = FastAPI(title="Lattice", version="0.1.0", lifespan=lifespan)
app.include_router(calculate_router)
app.include_router(calculations_router)
app.include_router(data_router)
app.include_router(workers_router)
app.include_router(health_router)
app.include_router(cache_router)
app.include_router(catalog_router)
app.include_router(batch_router)
app.include_router(calendars_router)
app.include_router(releases_router)
