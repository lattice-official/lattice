"""Tests for WorkerProcess — single subprocess lifecycle and protocol I/O."""

from __future__ import annotations

import asyncio
import struct
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from lattice_engine.workers.models import (
    ComputeRequest,
    WorkerCrashError,
    WorkerStartupError,
    WorkerState,
)
from lattice_engine.workers.process import WorkerProcess
from lattice_sdk.protocol import serialize_json

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _frame(payload: bytes) -> bytes:
    """Build a length-prefixed frame."""
    return struct.pack(">I", len(payload)) + payload


def _json_frame(obj: dict[str, Any]) -> bytes:
    """Build a length-prefixed JSON frame."""
    return _frame(serialize_json(obj))


def _ready_msg(calcs: list[str]) -> bytes:
    return _json_frame({"type": "ready", "calculations": calcs})


def _result_msg(calc: str, request_id: str) -> bytes:
    return _json_frame({"type": "result", "calc": calc, "request_id": request_id})


def _error_msg(calc: str, request_id: str, error_type: str = "ValueError") -> bytes:
    return _json_frame({
        "type": "error",
        "calc": calc,
        "request_id": request_id,
        "error_type": error_type,
        "message": "something failed",
        "traceback": "Traceback ...",
    })


def _heartbeat_ack() -> bytes:
    return _json_frame({"type": "heartbeat_ack"})


def _fake_arrow_data() -> bytes:
    """Some non-empty bytes standing in for Arrow IPC data."""
    return b"FAKE_ARROW_IPC_DATA_1234567890"


class FakeStreamReader:
    """Simulates asyncio.StreamReader from a pre-built byte buffer."""

    def __init__(self, data: bytes = b"") -> None:
        self._buffer = bytearray(data)
        self._pos = 0

    async def readexactly(self, n: int) -> bytes:
        if self._pos + n > len(self._buffer):
            partial = bytes(self._buffer[self._pos:])
            self._pos = len(self._buffer)
            raise asyncio.IncompleteReadError(partial, n)
        chunk = bytes(self._buffer[self._pos : self._pos + n])
        self._pos += n
        return chunk

    async def readline(self) -> bytes:
        idx = self._buffer.find(b"\n", self._pos)
        if idx == -1:
            line = bytes(self._buffer[self._pos:])
            self._pos = len(self._buffer)
            return line
        line = bytes(self._buffer[self._pos : idx + 1])
        self._pos = idx + 1
        return line


class HangingStreamReader:
    """StreamReader that blocks forever on read — for timeout tests."""

    async def readexactly(self, n: int) -> bytes:
        await asyncio.sleep(3600)  # Block until cancelled/timed out.
        return b""  # pragma: no cover

    async def readline(self) -> bytes:
        return b""


class FakeStreamWriter:
    """Simulates asyncio.StreamWriter that captures writes."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._closed = False

    def write(self, data: bytes) -> None:
        if self._closed:
            raise BrokenPipeError("Writer closed")
        self._buffer.extend(data)

    async def drain(self) -> None:
        if self._closed:
            raise BrokenPipeError("Writer closed")

    def get_written(self) -> bytes:
        return bytes(self._buffer)

    def close(self) -> None:
        self._closed = True


class FakeProcess:
    """Simulates asyncio.subprocess.Process."""

    def __init__(
        self,
        stdout_data: bytes = b"",
        stderr_data: bytes = b"",
        pid: int = 12345,
    ) -> None:
        self.stdin = FakeStreamWriter()
        self.stdout = FakeStreamReader(stdout_data)
        self.stderr = FakeStreamReader(stderr_data)
        self.pid = pid
        self.returncode: int | None = None
        self._wait_event = asyncio.Event()

    async def wait(self) -> int:
        await self._wait_event.wait()
        assert self.returncode is not None
        return self.returncode

    def terminate(self) -> None:
        pass

    def kill(self) -> None:
        self.returncode = -9
        self._wait_event.set()

    def simulate_exit(self, code: int = 0) -> None:
        self.returncode = code
        self._wait_event.set()


def _make_worker(**kwargs: Any) -> WorkerProcess:
    """Create a WorkerProcess with dummy paths."""
    from pathlib import Path

    return WorkerProcess(
        worker_id=kwargs.get("worker_id", "test-pack-0"),
        calc_pack=kwargs.get("calc_pack", "test-pack"),
        python_path=kwargs.get("python_path", Path("/usr/bin/python3")),
        package_name=kwargs.get("package_name", "test_pack"),
        cwd=kwargs.get("cwd", Path("/tmp")),
    )


# ---------------------------------------------------------------------------
# Start
# ---------------------------------------------------------------------------


class TestWorkerProcessStart:
    async def test_start_reads_ready_and_transitions(self) -> None:
        worker = _make_worker()
        fake_proc = FakeProcess(
            stdout_data=_ready_msg(["calc_a", "calc_b"]),
            stderr_data=b"",
        )

        with patch(
            "lattice_engine.workers.process.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ):
            await worker.start(timeout=5.0)

        assert worker.state == WorkerState.READY
        assert worker.calculations == ["calc_a", "calc_b"]
        assert worker.pid == 12345
        assert worker.started_at is not None
        assert worker.last_heartbeat is not None

    async def test_start_timeout_raises_startup_error(self) -> None:
        worker = _make_worker()
        # Use a hanging reader so asyncio.wait_for actually times out.
        fake_proc = FakeProcess(stdout_data=b"", stderr_data=b"")
        fake_proc.stdout = HangingStreamReader()  # type: ignore[assignment]

        with patch(
            "lattice_engine.workers.process.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ), pytest.raises(WorkerStartupError, match="did not send ready signal"):
            await worker.start(timeout=0.1)

        assert worker.state == WorkerState.FAILED

    async def test_start_crash_before_ready_raises(self) -> None:
        worker = _make_worker()
        # Partial data that triggers IncompleteReadError.
        fake_proc = FakeProcess(stdout_data=b"\x00\x00", stderr_data=b"")

        with patch(
            "lattice_engine.workers.process.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ), pytest.raises(WorkerStartupError, match="crashed before"):
            await worker.start(timeout=5.0)

        assert worker.state == WorkerState.FAILED

    async def test_start_invalid_ready_raises(self) -> None:
        worker = _make_worker()
        fake_proc = FakeProcess(
            stdout_data=_json_frame({"type": "foo"}),
            stderr_data=b"",
        )

        with patch(
            "lattice_engine.workers.process.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ), pytest.raises(WorkerStartupError, match="invalid ready"):
            await worker.start(timeout=5.0)

    async def test_start_python_not_found_raises(self) -> None:
        from pathlib import Path

        worker = _make_worker(python_path=Path("/nonexistent/python"))
        with pytest.raises(WorkerStartupError, match="not found"):
            await worker.start()


# ---------------------------------------------------------------------------
# Send compute
# ---------------------------------------------------------------------------


class TestSendCompute:
    async def test_successful_compute_roundtrip(self) -> None:
        arrow_data = _fake_arrow_data()
        stdout_data = (
            _ready_msg(["calc_a"])
            + _result_msg("calc_a", "req-1")
            + _frame(arrow_data)
        )
        worker = _make_worker()
        fake_proc = FakeProcess(stdout_data=stdout_data, stderr_data=b"")

        with patch(
            "lattice_engine.workers.process.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ):
            await worker.start(timeout=5.0)

        request = ComputeRequest(
            calc_name="calc_a",
            request_id="req-1",
            inputs={"data": b"input_frame"},
            input_names=["data"],
            params={"window": 20},
        )
        result = await worker.send_compute(request)
        assert result.success is True
        assert result.data == arrow_data
        assert result.request_id == "req-1"
        assert worker.state == WorkerState.READY

    async def test_error_response_returns_error_result(self) -> None:
        stdout_data = (
            _ready_msg(["calc_a"])
            + _error_msg("calc_a", "req-2")
        )
        worker = _make_worker()
        fake_proc = FakeProcess(stdout_data=stdout_data, stderr_data=b"")

        with patch(
            "lattice_engine.workers.process.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ):
            await worker.start(timeout=5.0)

        request = ComputeRequest(
            calc_name="calc_a",
            request_id="req-2",
            inputs={"data": b"input_frame"},
            input_names=["data"],
        )
        result = await worker.send_compute(request)
        assert result.success is False
        assert result.error is not None
        assert result.error.error_type == "ValueError"
        assert "something failed" in result.error.message
        assert worker.state == WorkerState.READY

    async def test_crash_during_compute_raises(self) -> None:
        # Only provide ready data, no compute response.
        stdout_data = _ready_msg(["calc_a"])
        worker = _make_worker()
        fake_proc = FakeProcess(stdout_data=stdout_data, stderr_data=b"")

        with patch(
            "lattice_engine.workers.process.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ):
            await worker.start(timeout=5.0)

        request = ComputeRequest(
            calc_name="calc_a",
            request_id="req-3",
            inputs={"data": b"input_frame"},
            input_names=["data"],
        )
        with pytest.raises(WorkerCrashError):
            await worker.send_compute(request)
        assert worker.state == WorkerState.DEAD

    async def test_state_transitions_busy_then_ready(self) -> None:
        arrow_data = _fake_arrow_data()
        stdout_data = (
            _ready_msg(["calc_a"])
            + _result_msg("calc_a", "req-4")
            + _frame(arrow_data)
        )
        worker = _make_worker()
        fake_proc = FakeProcess(stdout_data=stdout_data, stderr_data=b"")

        with patch(
            "lattice_engine.workers.process.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ):
            await worker.start(timeout=5.0)

        assert worker.state == WorkerState.READY

        request = ComputeRequest(
            calc_name="calc_a",
            request_id="req-4",
            inputs={},
            input_names=[],
        )
        # We can't observe BUSY mid-call easily with fakes, but we verify
        # the final state transitions correctly.
        result = await worker.send_compute(request)
        assert result.success is True
        assert worker.state == WorkerState.READY

    async def test_send_compute_on_dead_worker_raises(self) -> None:
        stdout_data = _ready_msg(["calc_a"])
        worker = _make_worker()
        fake_proc = FakeProcess(stdout_data=stdout_data, stderr_data=b"")

        with patch(
            "lattice_engine.workers.process.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ):
            await worker.start(timeout=5.0)

        # Simulate death.
        worker._state = WorkerState.DEAD
        worker._dead_event.set()

        request = ComputeRequest(
            calc_name="calc_a", request_id="req-dead", inputs={}, input_names=[]
        )
        with pytest.raises(WorkerCrashError, match="not ready"):
            await worker.send_compute(request)


# ---------------------------------------------------------------------------
# Heartbeat
# ---------------------------------------------------------------------------


class TestHeartbeat:
    async def test_heartbeat_success(self) -> None:
        stdout_data = _ready_msg(["calc_a"]) + _heartbeat_ack()
        worker = _make_worker()
        fake_proc = FakeProcess(stdout_data=stdout_data, stderr_data=b"")

        with patch(
            "lattice_engine.workers.process.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ):
            await worker.start(timeout=5.0)

        old_hb = worker.last_heartbeat
        ok = await worker.heartbeat(timeout=5.0)
        assert ok is True
        assert worker.last_heartbeat is not None
        assert worker.last_heartbeat >= old_hb  # type: ignore[operator]

    async def test_heartbeat_timeout_returns_false(self) -> None:
        # No heartbeat ack on stdout -> timeout.
        stdout_data = _ready_msg(["calc_a"])
        worker = _make_worker()
        fake_proc = FakeProcess(stdout_data=stdout_data, stderr_data=b"")

        with patch(
            "lattice_engine.workers.process.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ):
            await worker.start(timeout=5.0)

        ok = await worker.heartbeat(timeout=0.1)
        assert ok is False

    async def test_heartbeat_on_dead_worker_returns_false(self) -> None:
        worker = _make_worker()
        worker._state = WorkerState.DEAD
        ok = await worker.heartbeat()
        assert ok is False


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------


class TestShutdown:
    async def test_graceful_shutdown(self) -> None:
        stdout_data = _ready_msg(["calc_a"])
        worker = _make_worker()
        fake_proc = FakeProcess(stdout_data=stdout_data, stderr_data=b"")

        with patch(
            "lattice_engine.workers.process.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ):
            await worker.start(timeout=5.0)

        # Simulate the process exiting cleanly after receiving shutdown.
        async def _exit_soon() -> None:
            await asyncio.sleep(0.05)
            fake_proc.simulate_exit(0)

        asyncio.create_task(_exit_soon())
        await worker.shutdown(grace_period=2.0)

        assert worker.state == WorkerState.DEAD

    async def test_shutdown_already_dead_is_noop(self) -> None:
        worker = _make_worker()
        worker._state = WorkerState.DEAD
        await worker.shutdown()  # Should not raise.
        assert worker.state == WorkerState.DEAD


# ---------------------------------------------------------------------------
# Monitor task
# ---------------------------------------------------------------------------


class TestMonitorTask:
    async def test_unexpected_exit_sets_dead_state(self) -> None:
        stdout_data = _ready_msg(["calc_a"])
        worker = _make_worker()
        fake_proc = FakeProcess(stdout_data=stdout_data, stderr_data=b"")

        with patch(
            "lattice_engine.workers.process.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ):
            await worker.start(timeout=5.0)

        assert worker.state == WorkerState.READY

        # Simulate unexpected crash.
        fake_proc.simulate_exit(1)
        await asyncio.sleep(0.05)  # Give monitor task a tick.

        assert worker.state == WorkerState.DEAD
        assert worker._dead_event.is_set()


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


class TestGetStatus:
    async def test_status_fields(self) -> None:
        stdout_data = _ready_msg(["calc_a", "calc_b"])
        worker = _make_worker()
        fake_proc = FakeProcess(stdout_data=stdout_data, stderr_data=b"")

        with patch(
            "lattice_engine.workers.process.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ):
            await worker.start(timeout=5.0)

        status = worker.get_status()
        assert status.worker_id == "test-pack-0"
        assert status.pid == 12345
        assert status.state == "ready"
        assert status.calculations == ["calc_a", "calc_b"]
        assert status.started_at is not None
        assert status.last_heartbeat is not None
        assert status.uptime_seconds is not None
        assert status.uptime_seconds >= 0

        d = status.to_dict()
        assert d["worker_id"] == "test-pack-0"
        assert d["state"] == "ready"
