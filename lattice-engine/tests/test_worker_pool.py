"""Tests for WorkerPool — per-calc-pack worker pool management."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from lattice_engine.config import CalcPackConfig
from lattice_engine.registry.models import CalcPackInfo, CalculationEntry
from lattice_engine.registry.registry import FunctionRegistry
from lattice_engine.workers.models import (
    ComputeRequest,
    WorkerCrashError,
    WorkerRegistrationError,
    WorkerStartupError,
    WorkerState,
)
from lattice_engine.workers.pool import WorkerPool
from lattice_engine.workers.process import WorkerProcess

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_config(**kwargs: Any) -> CalcPackConfig:
    return CalcPackConfig(
        name=kwargs.get("name", "test-pack"),
        path=kwargs.get("path", "./test-pack"),
        python=kwargs.get("python", ".venv/bin/python"),
        max_workers=kwargs.get("max_workers", 2),
        restart_policy=kwargs.get("restart_policy", "always"),
    )


def _make_registry(
    calc_pack: str = "test-pack",
    package: str = "test_pack",
    calcs: list[str] | None = None,
) -> FunctionRegistry:
    """Build a FunctionRegistry with fake entries (no YAML needed)."""
    registry = FunctionRegistry()
    calc_names = calcs or ["calc_a", "calc_b"]

    # Inject directly into internal state.
    registry._calc_packs[calc_pack] = CalcPackInfo(
        name=calc_pack, package=package, version="1.0.0", requires_python=None
    )
    for name in calc_names:
        registry._entries[name] = CalculationEntry(
            name=name,
            description=f"Test calc {name}",
            lookback=None,
            lookback_param=None,
            dependencies={},
            parameters={},
            calc_pack=calc_pack,
        )
    return registry


def _make_pool(
    config: CalcPackConfig | None = None,
    registry: FunctionRegistry | None = None,
    base_path: Path | None = None,
) -> WorkerPool:
    config = config or _make_config()
    registry = registry or _make_registry()
    base_path = base_path or Path("/fake/base")
    pack_info = registry.get_calc_pack_info(config.name)
    assert pack_info is not None
    return WorkerPool(
        config=config,
        package_name=pack_info.package,
        registry=registry,
        base_path=base_path,
    )


class FakeWorkerProcess(WorkerProcess):
    """WorkerProcess subclass that doesn't actually spawn subprocesses."""

    def __init__(
        self,
        worker_id: str,
        calc_pack: str,
        calcs: list[str] | None = None,
        fail_start: bool = False,
        fail_compute: bool = False,
    ) -> None:
        super().__init__(
            worker_id=worker_id,
            calc_pack=calc_pack,
            python_path=Path("/fake/python"),
            package_name="fake_pack",
            cwd=Path("/fake/cwd"),
        )
        self._fake_calcs = calcs or ["calc_a", "calc_b"]
        self._fail_start = fail_start
        self._fail_compute = fail_compute

    async def start(self, timeout: float = 30.0) -> None:
        if self._fail_start:
            self._state = WorkerState.FAILED
            raise WorkerStartupError(f"Fake startup failure for {self.worker_id}")
        self._calculations = list(self._fake_calcs)
        self._state = WorkerState.READY

    async def send_compute(self, request: ComputeRequest) -> Any:
        if self._fail_compute:
            self._state = WorkerState.DEAD
            self._dead_event.set()
            raise WorkerCrashError(f"Fake crash for {self.worker_id}")
        self._state = WorkerState.BUSY
        # Simulate some work.
        await asyncio.sleep(0)
        self._state = WorkerState.READY
        from lattice_engine.workers.models import ComputeResult

        return ComputeResult.from_success(b"fake_data", request.request_id)

    async def heartbeat(self, timeout: float = 5.0) -> bool:
        return self._state == WorkerState.READY

    async def shutdown(self, grace_period: float = 5.0) -> None:
        self._state = WorkerState.DEAD

    @property
    def is_alive(self) -> bool:
        return self._state not in (WorkerState.DEAD, WorkerState.FAILED)


# ---------------------------------------------------------------------------
# Pool start
# ---------------------------------------------------------------------------


class TestPoolStart:
    async def test_starts_max_workers(self) -> None:
        pool = _make_pool()
        workers_created: list[FakeWorkerProcess] = []

        async def _fake_create() -> WorkerProcess:
            w = FakeWorkerProcess(
                worker_id=f"test-pack-{pool._next_worker_seq}",
                calc_pack="test-pack",
            )
            await w.start()  # Populates _calculations.
            pool._next_worker_seq += 1
            pool._validate_ready(w)
            pool._workers.append(w)
            async with pool._condition:
                pool._available.append(w)
                pool._condition.notify()
            workers_created.append(w)
            return w

        pool._create_and_start_worker = _fake_create  # type: ignore[assignment]
        # Skip python path validation.
        pool._python = Path(__file__)  # Exists.

        await pool.start()
        assert len(workers_created) == 2
        assert len(pool._workers) == 2

    async def test_validates_ready_against_registry(self) -> None:
        pool = _make_pool()
        pool._python = Path(__file__)

        async def _fake_create() -> WorkerProcess:
            w = FakeWorkerProcess(
                worker_id=f"test-pack-{pool._next_worker_seq}",
                calc_pack="test-pack",
                calcs=["wrong_calc"],  # Mismatch!
            )
            pool._next_worker_seq += 1
            pool._validate_ready(w)  # Should raise.
            pool._workers.append(w)
            return w

        pool._create_and_start_worker = _fake_create  # type: ignore[assignment]

        with pytest.raises(WorkerRegistrationError, match="registration mismatch"):
            await pool.start()

    async def test_startup_failure_shuts_down_started_workers(self) -> None:
        config = _make_config(max_workers=3)
        pool = _make_pool(config=config)
        pool._python = Path(__file__)

        call_count = 0
        started_workers: list[FakeWorkerProcess] = []

        async def _fake_create() -> WorkerProcess:
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                # Second worker fails.
                raise WorkerStartupError("Simulated failure")
            w = FakeWorkerProcess(
                worker_id=f"test-pack-{pool._next_worker_seq}",
                calc_pack="test-pack",
            )
            pool._next_worker_seq += 1
            pool._workers.append(w)
            async with pool._condition:
                pool._available.append(w)
            started_workers.append(w)
            return w

        pool._create_and_start_worker = _fake_create  # type: ignore[assignment]

        with pytest.raises(WorkerStartupError, match="Simulated failure"):
            await pool.start()

        # The first worker should have been shut down.
        for w in started_workers:
            assert w.state == WorkerState.DEAD


# ---------------------------------------------------------------------------
# Acquire / Release
# ---------------------------------------------------------------------------


class TestAcquireRelease:
    async def test_acquire_returns_ready_worker(self) -> None:
        pool = _make_pool()
        w = FakeWorkerProcess(worker_id="test-pack-0", calc_pack="test-pack")
        await w.start()
        pool._workers.append(w)
        pool._available.append(w)

        acquired = await pool.acquire()
        assert acquired is w

    async def test_acquire_blocks_when_all_busy(self) -> None:
        pool = _make_pool(config=_make_config(max_workers=1))
        w = FakeWorkerProcess(worker_id="test-pack-0", calc_pack="test-pack")
        await w.start()
        pool._workers.append(w)
        pool._available.append(w)

        # First acquire succeeds.
        acquired = await pool.acquire()
        assert acquired is w

        # Second acquire should block.
        acquire_done = asyncio.Event()

        async def _blocked_acquire() -> WorkerProcess:
            result = await pool.acquire()
            acquire_done.set()
            return result

        task = asyncio.create_task(_blocked_acquire())
        await asyncio.sleep(0.05)
        assert not acquire_done.is_set()

        # Release the worker — unblocks the acquire.
        await pool.release(w)
        await asyncio.wait_for(acquire_done.wait(), timeout=1.0)
        assert acquire_done.is_set()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def test_release_makes_worker_available(self) -> None:
        pool = _make_pool()
        w = FakeWorkerProcess(worker_id="test-pack-0", calc_pack="test-pack")
        await w.start()
        pool._workers.append(w)
        pool._available.append(w)

        acquired = await pool.acquire()
        assert len(pool._available) == 0
        await pool.release(acquired)
        assert len(pool._available) == 1


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


class TestDispatch:
    async def test_dispatch_success(self) -> None:
        pool = _make_pool()
        w = FakeWorkerProcess(worker_id="test-pack-0", calc_pack="test-pack")
        await w.start()
        pool._workers.append(w)
        pool._available.append(w)

        request = ComputeRequest(calc_name="calc_a", request_id="req-1")
        result = await pool.dispatch(request)
        assert result.success is True
        assert result.data == b"fake_data"

    async def test_dispatch_crash_returns_error_result(self) -> None:
        pool = _make_pool()
        w = FakeWorkerProcess(
            worker_id="test-pack-0", calc_pack="test-pack", fail_compute=True
        )
        await w.start()
        pool._workers.append(w)
        pool._available.append(w)

        request = ComputeRequest(calc_name="calc_a", request_id="req-crash")
        result = await pool.dispatch(request)
        assert result.success is False
        assert result.error is not None
        assert "WorkerCrashError" in result.error.error_type


# ---------------------------------------------------------------------------
# Crash recovery
# ---------------------------------------------------------------------------


class TestCrashRecovery:
    async def test_dead_worker_triggers_replacement(self) -> None:
        pool = _make_pool()
        pool._python = Path(__file__)

        replacement_created = asyncio.Event()

        async def _fake_create() -> WorkerProcess:
            w = FakeWorkerProcess(
                worker_id=f"test-pack-{pool._next_worker_seq}",
                calc_pack="test-pack",
            )
            pool._next_worker_seq += 1
            pool._workers.append(w)
            async with pool._condition:
                pool._available.append(w)
                pool._condition.notify()
            replacement_created.set()
            return w

        pool._create_and_start_worker = _fake_create  # type: ignore[assignment]

        # Add an initial worker.
        initial = FakeWorkerProcess(worker_id="test-pack-0", calc_pack="test-pack")
        await initial.start()
        pool._workers.append(initial)

        # Simulate death.
        initial._state = WorkerState.DEAD
        await pool._handle_worker_death(initial)

        await asyncio.wait_for(replacement_created.wait(), timeout=1.0)
        assert len(pool._workers) == 1  # Replacement only.
        assert pool._workers[0].worker_id == "test-pack-0"  # New worker.

    async def test_never_policy_no_replacement(self) -> None:
        config = _make_config(restart_policy="never")
        pool = _make_pool(config=config)

        initial = FakeWorkerProcess(worker_id="test-pack-0", calc_pack="test-pack")
        await initial.start()
        pool._workers.append(initial)

        initial._state = WorkerState.DEAD
        await pool._handle_worker_death(initial)

        assert len(pool._workers) == 0  # No replacement.


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


class TestCheckHealth:
    async def test_healthy_worker_passes(self) -> None:
        pool = _make_pool()
        w = FakeWorkerProcess(worker_id="test-pack-0", calc_pack="test-pack")
        await w.start()
        pool._workers.append(w)

        await pool.check_health(heartbeat_timeout=5.0)
        assert w.state == WorkerState.READY

    async def test_unhealthy_worker_replaced(self) -> None:
        pool = _make_pool()
        pool._python = Path(__file__)
        pool._next_worker_seq = 1  # So replacement gets a different ID.

        replacement_created = asyncio.Event()

        async def _fake_create() -> WorkerProcess:
            w = FakeWorkerProcess(
                worker_id=f"test-pack-{pool._next_worker_seq}",
                calc_pack="test-pack",
            )
            await w.start()
            pool._next_worker_seq += 1
            pool._workers.append(w)
            async with pool._condition:
                pool._available.append(w)
                pool._condition.notify()
            replacement_created.set()
            return w

        pool._create_and_start_worker = _fake_create  # type: ignore[assignment]

        # Create a worker that fails heartbeat.
        w = FakeWorkerProcess(worker_id="test-pack-0", calc_pack="test-pack")
        await w.start()
        pool._workers.append(w)

        # Override heartbeat to fail.
        w.heartbeat = AsyncMock(return_value=False)  # type: ignore[method-assign]

        await pool.check_health(heartbeat_timeout=1.0)
        await asyncio.wait_for(replacement_created.wait(), timeout=1.0)

        # Original worker removed, replacement added with different ID.
        assert all(wp.worker_id != "test-pack-0" for wp in pool._workers)
        assert len(pool._workers) == 1


# ---------------------------------------------------------------------------
# Shutdown / Restart
# ---------------------------------------------------------------------------


class TestShutdownRestart:
    async def test_shutdown_all(self) -> None:
        pool = _make_pool()
        workers = []
        for i in range(2):
            w = FakeWorkerProcess(worker_id=f"test-pack-{i}", calc_pack="test-pack")
            await w.start()
            pool._workers.append(w)
            workers.append(w)

        await pool.shutdown_all()
        assert all(w.state == WorkerState.DEAD for w in workers)
        assert pool._shutting_down is True

    async def test_restart_all_respawns(self) -> None:
        pool = _make_pool()
        pool._python = Path(__file__)

        # Add initial workers.
        for i in range(2):
            w = FakeWorkerProcess(worker_id=f"test-pack-{i}", calc_pack="test-pack")
            await w.start()
            pool._workers.append(w)
            pool._available.append(w)

        # Replace _create_and_start_worker for the restart.
        created: list[str] = []

        async def _fake_create() -> WorkerProcess:
            w = FakeWorkerProcess(
                worker_id=f"test-pack-{pool._next_worker_seq}",
                calc_pack="test-pack",
            )
            pool._next_worker_seq += 1
            pool._workers.append(w)
            async with pool._condition:
                pool._available.append(w)
                pool._condition.notify()
            created.append(w.worker_id)
            return w

        pool._create_and_start_worker = _fake_create  # type: ignore[assignment]

        await pool.restart_all()
        assert len(created) == 2
        assert len(pool._workers) == 2
        assert not pool._shutting_down


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


class TestPoolStatus:
    async def test_get_status(self) -> None:
        pool = _make_pool()
        w = FakeWorkerProcess(worker_id="test-pack-0", calc_pack="test-pack")
        await w.start()
        pool._workers.append(w)

        status = pool.get_status()
        assert status.calc_pack == "test-pack"
        assert status.max_workers == 2
        assert status.restart_policy == "always"
        assert len(status.workers) == 1

        d = status.to_dict()
        assert d["calc_pack"] == "test-pack"
        assert len(d["workers"]) == 1
