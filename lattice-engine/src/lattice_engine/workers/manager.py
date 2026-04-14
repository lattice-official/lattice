"""WorkerManager — top-level orchestrator for all calc pack worker pools.

The manager is the single entry point for the execution engine to dispatch
computation requests.  It routes each request to the correct calc pack's
pool based on the function registry, and owns the health check background
task lifecycle.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path

from lattice_engine.config import CalcPackConfig
from lattice_engine.registry.registry import FunctionRegistry
from lattice_engine.workers.health import health_check_loop
from lattice_engine.workers.models import (
    ComputeRequest,
    ComputeResult,
    ManagerStatus,
    WorkerError,
)
from lattice_engine.workers.pool import WorkerPool

logger = logging.getLogger("lattice.workers")


class WorkerManager:
    """Top-level manager for all calc pack worker pools."""

    def __init__(
        self,
        calc_pack_configs: list[CalcPackConfig],
        registry: FunctionRegistry,
        base_path: Path,
    ) -> None:
        self._configs = calc_pack_configs
        self._registry = registry
        self._base_path = base_path
        self._pools: dict[str, WorkerPool] = {}
        self._health_task: asyncio.Task[None] | None = None

    @property
    def pools(self) -> dict[str, WorkerPool]:
        """Read-only access to pools (used by health check loop)."""
        return self._pools

    # -- Startup -------------------------------------------------------------

    async def start_all(self) -> None:
        """Start worker pools for all configured calc packs.

        Pools are started concurrently.  A failure in one pool does **not**
        prevent other pools from starting — the failed pool is logged and
        skipped.  If *all* pools fail, :class:`WorkerError` is raised.
        """
        # Build pools.
        for config in self._configs:
            pack_info = self._registry.get_calc_pack_info(config.name)
            if pack_info is None:
                logger.warning(
                    "Calc pack '%s' not found in registry — skipping",
                    config.name,
                )
                continue

            pool = WorkerPool(
                config=config,
                package_name=pack_info.package,
                registry=self._registry,
                base_path=self._base_path,
            )
            self._pools[config.name] = pool

        if not self._pools:
            raise WorkerError("No calc pack pools could be created")

        # Start pools concurrently, allowing partial failure.
        results = await asyncio.gather(
            *(pool.start() for pool in self._pools.values()),
            return_exceptions=True,
        )

        failed: list[str] = []
        pool_names = list(self._pools.keys())
        for name, result in zip(pool_names, results, strict=True):
            if isinstance(result, BaseException):
                logger.error(
                    "Pool '%s' failed to start: %s", name, result
                )
                del self._pools[name]
                failed.append(name)

        if len(failed) == len(pool_names):
            raise WorkerError(
                f"All worker pools failed to start: {failed}"
            )

        if failed:
            logger.warning(
                "Started %d/%d pools (failed: %s)",
                len(self._pools),
                len(pool_names),
                failed,
            )

        # Start health check loop.
        self._health_task = asyncio.create_task(
            health_check_loop(self), name="health-check"
        )

    # -- Dispatch ------------------------------------------------------------

    async def dispatch(
        self, calc_name: str, request: ComputeRequest
    ) -> ComputeResult:
        """Route a compute request to the correct calc pack's worker pool.

        Raises:
            ValueError: If *calc_name* is not in the registry.
            WorkerError: If the owning calc pack has no running pool.
        """
        entry = self._registry.get(calc_name)
        if entry is None:
            raise ValueError(f"Unknown calculation: '{calc_name}'")

        pool = self._pools.get(entry.calc_pack)
        if pool is None:
            raise WorkerError(
                f"No running pool for calc pack '{entry.calc_pack}' "
                f"(required by calculation '{calc_name}')"
            )

        return await pool.dispatch(request)

    # -- Management ----------------------------------------------------------

    async def restart_pack(self, calc_pack: str) -> None:
        """Restart all workers for a specific calc pack.

        Raises:
            ValueError: If *calc_pack* is not a known pool.
        """
        pool = self._pools.get(calc_pack)
        if pool is None:
            raise ValueError(f"Unknown calc pack: '{calc_pack}'")
        await pool.restart_all()

    def get_status(self) -> ManagerStatus:
        """Return status of all worker pools for the status endpoint."""
        return ManagerStatus(
            pools=[pool.get_status() for pool in self._pools.values()]
        )

    # -- Shutdown ------------------------------------------------------------

    async def shutdown(self) -> None:
        """Cancel the health check loop and shut down all pools."""
        if self._health_task is not None and not self._health_task.done():
            self._health_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._health_task

        await asyncio.gather(
            *(pool.shutdown_all() for pool in self._pools.values()),
            return_exceptions=True,
        )
        logger.info("WorkerManager shut down")
