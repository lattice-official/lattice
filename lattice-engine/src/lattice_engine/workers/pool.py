"""WorkerPool — manages a pool of workers for a single calc pack.

Each calc pack gets one pool with ``max_workers`` long-lived subprocess
workers.  The pool handles acquire/release semantics (blocking when all
workers are busy), validates worker readiness against the registry, and
replaces crashed workers according to the configured restart policy.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING

from lattice_engine.config import CalcPackConfig
from lattice_engine.workers.models import (
    ComputeRequest,
    ComputeResult,
    PoolStatus,
    WorkerCrashError,
    WorkerPoolExhaustedError,
    WorkerRegistrationError,
    WorkerStartupError,
    WorkerState,
)
from lattice_engine.workers.process import WorkerProcess

if TYPE_CHECKING:
    from lattice_engine.registry.registry import FunctionRegistry

logger = logging.getLogger("lattice.workers")


class WorkerPool:
    """Pool of workers for a single calc pack."""

    def __init__(
        self,
        config: CalcPackConfig,
        package_name: str,
        registry: FunctionRegistry,
        base_path: Path,
    ) -> None:
        self._config = config
        self._package_name = package_name
        self._registry = registry
        self._pack_dir = (base_path / config.path).resolve()
        self._python = (self._pack_dir / config.python).absolute()

        self._workers: list[WorkerProcess] = []
        self._available: deque[WorkerProcess] = deque()
        self._condition = asyncio.Condition()
        self._next_worker_seq: int = 0
        self._shutting_down: bool = False

    # -- Startup -------------------------------------------------------------

    async def start(self) -> None:
        """Spawn ``max_workers`` processes and validate readiness.

        Fail-fast: if any worker fails to start, all already-started workers
        are shut down and :class:`WorkerStartupError` is raised.
        """
        if not self._python.is_file():
            raise WorkerStartupError(
                f"Python interpreter not found at {self._python} — "
                f"ensure the calc pack venv is created for '{self._config.name}'"
            )

        started: list[WorkerProcess] = []
        try:
            for _ in range(self._config.max_workers):
                worker = await self._create_and_start_worker()
                started.append(worker)
        except Exception:
            # Shut down any workers that did start.
            for w in started:
                await w.shutdown()
            self._workers.clear()
            self._available.clear()
            raise

        logger.info(
            "Pool '%s' started with %d workers",
            self._config.name,
            len(self._workers),
        )

    async def _create_and_start_worker(self) -> WorkerProcess:
        """Create, start, and validate a single worker."""
        worker_id = f"{self._config.name}-{self._next_worker_seq}"
        self._next_worker_seq += 1

        worker = WorkerProcess(
            worker_id=worker_id,
            calc_pack=self._config.name,
            python_path=self._python,
            package_name=self._package_name,
            cwd=self._pack_dir,
        )
        await worker.start()
        self._validate_ready(worker)

        self._workers.append(worker)
        async with self._condition:
            self._available.append(worker)
            self._condition.notify()
        return worker

    def _validate_ready(self, worker: WorkerProcess) -> None:
        """Check that the worker's calculation list matches the registry."""
        expected = {
            e.name for e in self._registry.get_by_calc_pack(self._config.name)
        }
        actual = set(worker.calculations)
        if expected != actual:
            missing = expected - actual
            extra = actual - expected
            parts: list[str] = []
            if missing:
                parts.append(f"missing: {sorted(missing)}")
            if extra:
                parts.append(f"unexpected: {sorted(extra)}")
            raise WorkerRegistrationError(
                f"Worker {worker.worker_id} registration mismatch for "
                f"'{self._config.name}': {', '.join(parts)}"
            )

    # -- Acquire / Release ---------------------------------------------------

    async def acquire(self) -> WorkerProcess:
        """Get an available worker.  Blocks if all are busy.

        Raises:
            WorkerPoolExhaustedError: If the pool is shutting down or has no
                living workers and cannot recover.
        """
        async with self._condition:
            while True:
                # Try to find a READY worker in the available deque.
                while self._available:
                    worker = self._available.popleft()
                    if worker.state == WorkerState.READY:
                        return worker
                    # Skip dead/unhealthy workers.

                # Check if the pool can still serve requests.
                living = [
                    w for w in self._workers
                    if w.state not in (WorkerState.DEAD, WorkerState.FAILED)
                ]
                if not living and self._shutting_down:
                    raise WorkerPoolExhaustedError(
                        f"Pool '{self._config.name}' has no living workers "
                        f"and is shutting down"
                    )

                await self._condition.wait()

    async def release(self, worker: WorkerProcess) -> None:
        """Return a worker to the available pool after use."""
        if worker.state == WorkerState.READY:
            async with self._condition:
                self._available.append(worker)
                self._condition.notify()
        elif worker.state == WorkerState.DEAD:
            asyncio.create_task(
                self._handle_worker_death(worker),
                name=f"death-{worker.worker_id}",
            )

    # -- Dispatch (convenience) ----------------------------------------------

    async def dispatch(self, request: ComputeRequest) -> ComputeResult:
        """Acquire a worker, run the computation, and release."""
        worker = await self.acquire()
        try:
            result = await worker.send_compute(request)
            return result
        except WorkerCrashError as exc:
            return ComputeResult.from_crash(str(exc), request.request_id)
        finally:
            await self.release(worker)

    # -- Crash recovery ------------------------------------------------------

    async def _handle_worker_death(self, dead_worker: WorkerProcess) -> None:
        """Replace a dead worker based on the restart policy."""
        if dead_worker in self._workers:
            self._workers.remove(dead_worker)

        await dead_worker.shutdown()  # Ensure cleanup.

        policy = self._config.restart_policy
        if policy in ("always", "on_failure") and not self._shutting_down:
            logger.info(
                "Replacing dead worker %s (policy=%s)",
                dead_worker.worker_id,
                policy,
            )
            try:
                await self._create_and_start_worker()
            except Exception:
                logger.exception(
                    "Failed to spawn replacement for %s",
                    dead_worker.worker_id,
                )
        elif policy == "never":
            logger.warning(
                "Worker %s died; restart_policy=never, pool degraded "
                "(%d/%d workers)",
                dead_worker.worker_id,
                len(self._workers),
                self._config.max_workers,
            )

        # Wake any blocked acquire() calls to re-check state.
        async with self._condition:
            self._condition.notify_all()

    # -- Health check --------------------------------------------------------

    async def check_health(self, heartbeat_timeout: float) -> None:
        """Heartbeat all READY workers; replace unhealthy ones.

        Called periodically by the health check loop.
        """
        for worker in list(self._workers):
            if worker.state != WorkerState.READY:
                continue
            ok = await worker.heartbeat(timeout=heartbeat_timeout)
            if not ok:
                logger.warning(
                    "Worker %s failed heartbeat, marking unhealthy",
                    worker.worker_id,
                )
                worker._state = WorkerState.UNHEALTHY
                await self._handle_worker_death(worker)

    # -- Restart / Shutdown --------------------------------------------------

    async def restart_all(self) -> None:
        """Drain in-flight requests, shut down all workers, and respawn.

        Waits indefinitely for all BUSY workers to finish before shutting down.
        """
        # Wait for all workers to leave BUSY state.
        async with self._condition:
            while any(w.state == WorkerState.BUSY for w in self._workers):
                await self._condition.wait()

        await self.shutdown_all()

        # Reset pool state and respawn.
        self._workers.clear()
        self._available.clear()
        self._shutting_down = False
        await self.start()

    async def shutdown_all(self, grace_period: float = 5.0) -> None:
        """Graceful shutdown of all workers in the pool."""
        self._shutting_down = True
        async with self._condition:
            self._condition.notify_all()  # Unblock any waiting acquires.

        await asyncio.gather(
            *(w.shutdown(grace_period) for w in self._workers),
            return_exceptions=True,
        )

    # -- Status --------------------------------------------------------------

    def get_status(self) -> PoolStatus:
        """Build a status snapshot for the API layer."""
        return PoolStatus(
            calc_pack=self._config.name,
            workers=[w.get_status() for w in self._workers],
            max_workers=self._config.max_workers,
            restart_policy=self._config.restart_policy,
        )
