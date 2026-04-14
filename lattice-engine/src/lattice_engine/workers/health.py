"""Periodic health check loop for worker heartbeats.

This module provides a single coroutine that runs indefinitely, heartbeating
all non-busy workers across every pool.  It is started as a background
``asyncio.Task`` by the :class:`~lattice_engine.workers.manager.WorkerManager`
and cancelled during shutdown.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lattice_engine.workers.manager import WorkerManager

logger = logging.getLogger("lattice.workers")

_DEFAULT_INTERVAL = 10.0
_DEFAULT_HEARTBEAT_TIMEOUT = 5.0


async def health_check_loop(
    manager: WorkerManager,
    interval: float = _DEFAULT_INTERVAL,
    heartbeat_timeout: float = _DEFAULT_HEARTBEAT_TIMEOUT,
) -> None:
    """Run periodic heartbeat checks on all non-busy workers.

    This coroutine runs forever and should be launched as a background task.
    It is cancelled during manager shutdown.
    """
    while True:
        await asyncio.sleep(interval)
        for pool in manager.pools.values():
            try:
                await pool.check_health(heartbeat_timeout)
            except Exception:
                logger.exception(
                    "Health check failed for pool '%s'", pool._config.name
                )
