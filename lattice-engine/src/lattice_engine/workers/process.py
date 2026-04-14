"""WorkerProcess — lifecycle manager for a single calc pack subprocess.

Each ``WorkerProcess`` wraps one ``asyncio.subprocess.Process``, handles the
length-prefixed protocol (ready, compute, heartbeat, shutdown), and monitors
the process for unexpected death via a background task.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from lattice_engine.workers.models import (
    ComputeRequest,
    ComputeResult,
    WorkerCrashError,
    WorkerStartupError,
    WorkerState,
    WorkerStatus,
    _now_utc,
)
from lattice_engine.workers.protocol import (
    async_read_message,
    async_write_message,
    deserialize_json,
    serialize_json,
)

logger = logging.getLogger("lattice.workers")

_DEFAULT_STARTUP_TIMEOUT = 30.0
_DEFAULT_SHUTDOWN_GRACE = 5.0
_DEFAULT_SHUTDOWN_KILL_WAIT = 2.0


class WorkerProcess:
    """Manages a single subprocess worker for a calc pack."""

    def __init__(
        self,
        worker_id: str,
        calc_pack: str,
        python_path: Path,
        package_name: str,
        cwd: Path,
    ) -> None:
        self.worker_id = worker_id
        self.calc_pack = calc_pack
        self._python_path = python_path
        self._package_name = package_name
        self._cwd = cwd

        self._process: asyncio.subprocess.Process | None = None
        self._state: WorkerState = WorkerState.STARTING
        self._calculations: list[str] = []
        self._last_heartbeat: datetime | None = None
        self._started_at: datetime | None = None
        self._monitor_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._dead_event = asyncio.Event()

    # -- Properties ----------------------------------------------------------

    @property
    def state(self) -> WorkerState:
        return self._state

    @property
    def calculations(self) -> list[str]:
        return list(self._calculations)

    @property
    def last_heartbeat(self) -> datetime | None:
        return self._last_heartbeat

    @property
    def started_at(self) -> datetime | None:
        return self._started_at

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process else None

    @property
    def is_alive(self) -> bool:
        return self._process is not None and self._process.returncode is None

    # -- Lifecycle -----------------------------------------------------------

    async def start(self, timeout: float = _DEFAULT_STARTUP_TIMEOUT) -> None:
        """Spawn the subprocess and wait for the ready signal.

        Raises:
            WorkerStartupError: If the process fails to start, crashes before
                sending the ready signal, or the ready signal is invalid.
        """
        if not self._python_path.exists():
            raise WorkerStartupError(
                f"Python interpreter not found at {self._python_path} — "
                f"ensure the calc pack venv is created"
            )

        try:
            self._process = await asyncio.create_subprocess_exec(
                str(self._python_path),
                "-m",
                "lattice_sdk.harness",
                self._package_name,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(self._cwd),
            )
        except OSError as exc:
            self._state = WorkerState.FAILED
            raise WorkerStartupError(
                f"Failed to spawn worker {self.worker_id}: {exc}"
            ) from exc

        # Start draining stderr immediately (before reading ready) so the
        # subprocess doesn't block if it prints warnings during import.
        self._stderr_task = asyncio.create_task(
            self._drain_stderr(), name=f"stderr-{self.worker_id}"
        )

        try:
            ready_msg = await asyncio.wait_for(
                self._read_ready(), timeout=timeout
            )
        except TimeoutError as exc:
            await self._kill_process()
            self._state = WorkerState.FAILED
            raise WorkerStartupError(
                f"Worker {self.worker_id} did not send ready signal "
                f"within {timeout}s"
            ) from exc
        except asyncio.IncompleteReadError as exc:
            await self._kill_process()
            self._state = WorkerState.FAILED
            raise WorkerStartupError(
                f"Worker {self.worker_id} crashed before sending ready signal"
            ) from exc

        self._calculations = ready_msg["calculations"]
        self._state = WorkerState.READY
        now = _now_utc()
        self._started_at = now
        self._last_heartbeat = now

        self._monitor_task = asyncio.create_task(
            self._monitor_process(), name=f"monitor-{self.worker_id}"
        )

        logger.info(
            "Worker %s (PID %s) ready with %d calculations",
            self.worker_id,
            self.pid,
            len(self._calculations),
        )

    async def _read_ready(self) -> dict[str, Any]:
        """Read and validate the ready message from stdout."""
        assert self._process is not None
        assert self._process.stdout is not None
        raw = await async_read_message(self._process.stdout)
        msg: dict[str, Any] = deserialize_json(raw)
        if msg.get("type") != "ready" or "calculations" not in msg:
            raise WorkerStartupError(
                f"Worker {self.worker_id} sent invalid ready message: {msg}"
            )
        return msg

    # -- Compute dispatch ----------------------------------------------------

    async def send_compute(self, request: ComputeRequest) -> ComputeResult:
        """Send a compute request and wait for the response.

        Raises:
            WorkerCrashError: If the worker process dies during the operation.
        """
        assert self._process is not None
        assert self._process.stdin is not None
        assert self._process.stdout is not None

        if self._state != WorkerState.READY:
            raise WorkerCrashError(
                f"Worker {self.worker_id} is not ready (state={self._state.value})"
            )

        self._state = WorkerState.BUSY
        try:
            if self._dead_event.is_set():
                raise WorkerCrashError(
                    f"Worker {self.worker_id} is already dead"
                )

            # Write control frame.
            await async_write_message(
                self._process.stdin,
                serialize_json(request.to_control_msg()),
            )

            # Write input Arrow IPC frames.
            for name in request.input_names:
                await async_write_message(
                    self._process.stdin, request.inputs[name]
                )

            # Read response header.
            raw = await async_read_message(self._process.stdout)
            response = deserialize_json(raw)

            if response.get("type") == "error":
                return ComputeResult.from_error(response, request.request_id)

            # Read output Arrow IPC frame.
            output_data = await async_read_message(self._process.stdout)
            return ComputeResult.from_success(output_data, request.request_id)

        except (
            asyncio.IncompleteReadError,
            BrokenPipeError,
            ConnectionResetError,
        ) as exc:
            self._state = WorkerState.DEAD
            self._dead_event.set()
            raise WorkerCrashError(
                f"Worker {self.worker_id} crashed during compute: {exc}"
            ) from exc
        finally:
            if self._state == WorkerState.BUSY:
                self._state = WorkerState.READY

    # -- Heartbeat -----------------------------------------------------------

    async def heartbeat(self, timeout: float = 5.0) -> bool:
        """Send a heartbeat and wait for acknowledgement.

        Returns ``True`` on success, ``False`` on failure (no exception raised).
        """
        if not self.is_alive or self._state != WorkerState.READY:
            return False

        assert self._process is not None
        assert self._process.stdin is not None
        assert self._process.stdout is not None

        try:
            await async_write_message(
                self._process.stdin,
                serialize_json({"type": "heartbeat"}),
            )
            raw = await asyncio.wait_for(
                async_read_message(self._process.stdout), timeout=timeout
            )
            msg = deserialize_json(raw)
            if msg.get("type") == "heartbeat_ack":
                self._last_heartbeat = _now_utc()
                return True
            return False
        except (
            TimeoutError,
            asyncio.IncompleteReadError,
            BrokenPipeError,
            ConnectionResetError,
        ):
            return False

    # -- Shutdown ------------------------------------------------------------

    async def shutdown(
        self,
        grace_period: float = _DEFAULT_SHUTDOWN_GRACE,
    ) -> None:
        """Graceful shutdown: send message, wait, SIGTERM, then SIGKILL."""
        if self._state == WorkerState.DEAD or self._process is None:
            self._cancel_background_tasks()
            return

        self._state = WorkerState.SHUTTING_DOWN

        # Stage 1: send shutdown message.
        try:
            assert self._process.stdin is not None
            await async_write_message(
                self._process.stdin,
                serialize_json({"type": "shutdown"}),
            )
        except (BrokenPipeError, ConnectionResetError):
            pass  # Already dead.

        # Stage 2: wait for clean exit.
        try:
            await asyncio.wait_for(
                self._process.wait(), timeout=grace_period
            )
        except TimeoutError:
            # Stage 3: SIGTERM + wait.
            logger.warning(
                "Worker %s did not exit within %ss, sending SIGTERM",
                self.worker_id,
                grace_period,
            )
            try:
                self._process.terminate()
                await asyncio.wait_for(
                    self._process.wait(),
                    timeout=_DEFAULT_SHUTDOWN_KILL_WAIT,
                )
            except TimeoutError:
                # Stage 4: SIGKILL.
                logger.warning(
                    "Worker %s did not respond to SIGTERM, sending SIGKILL",
                    self.worker_id,
                )
                self._process.kill()
                await self._process.wait()

        self._state = WorkerState.DEAD
        self._cancel_background_tasks()
        logger.info(
            "Worker %s shut down (exit code %s)",
            self.worker_id,
            self._process.returncode,
        )

    # -- Background tasks ----------------------------------------------------

    async def _monitor_process(self) -> None:
        """Background task: detect unexpected process death."""
        assert self._process is not None
        await self._process.wait()
        if self._state not in (WorkerState.SHUTTING_DOWN, WorkerState.DEAD):
            logger.error(
                "Worker %s (PID %s) died unexpectedly with exit code %s",
                self.worker_id,
                self.pid,
                self._process.returncode,
            )
            self._state = WorkerState.DEAD
            self._dead_event.set()

    async def _drain_stderr(self) -> None:
        """Background task: read stderr and log each line."""
        assert self._process is not None
        assert self._process.stderr is not None
        while True:
            line = await self._process.stderr.readline()
            if not line:
                break  # EOF — process has exited.
            text = line.decode("utf-8", errors="replace").rstrip()
            logger.info("[%s] %s", self.worker_id, text)

    def _cancel_background_tasks(self) -> None:
        """Cancel monitor and stderr reader tasks."""
        if self._monitor_task is not None and not self._monitor_task.done():
            self._monitor_task.cancel()
        if self._stderr_task is not None and not self._stderr_task.done():
            self._stderr_task.cancel()

    async def _kill_process(self) -> None:
        """Force-kill the subprocess (used during failed startup)."""
        if self._process is not None and self._process.returncode is None:
            self._process.kill()
            await self._process.wait()
        self._cancel_background_tasks()

    # -- Status --------------------------------------------------------------

    def get_status(self) -> WorkerStatus:
        """Build a status snapshot for the API layer."""
        now = _now_utc()
        uptime: float | None = None
        if self._started_at is not None:
            uptime = (now - self._started_at).total_seconds()

        return WorkerStatus(
            worker_id=self.worker_id,
            pid=self.pid,
            state=self._state.value,
            calculations=list(self._calculations),
            last_heartbeat=(
                self._last_heartbeat.isoformat() if self._last_heartbeat else None
            ),
            started_at=(
                self._started_at.isoformat() if self._started_at else None
            ),
            uptime_seconds=uptime,
        )
