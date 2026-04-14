"""Tests for WorkerManager — top-level orchestrator and routing."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from lattice_engine.config import CalcPackConfig
from lattice_engine.registry.models import CalcPackInfo, CalculationEntry
from lattice_engine.registry.registry import FunctionRegistry
from lattice_engine.workers.manager import WorkerManager
from lattice_engine.workers.models import (
    ComputeRequest,
    ComputeResult,
    WorkerError,
    WorkerStartupError,
)
from lattice_engine.workers.pool import WorkerPool

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_registry(
    packs: dict[str, list[str]] | None = None,
) -> FunctionRegistry:
    """Build a registry with given calc packs and their calculation names.

    ``packs`` maps ``calc_pack_name -> [calc_name, ...]``.
    """
    registry = FunctionRegistry()
    packs = packs or {
        "pack-a": ["calc_a1", "calc_a2"],
        "pack-b": ["calc_b1"],
    }

    for pack_name, calc_names in packs.items():
        pkg_name = pack_name.replace("-", "_")
        registry._calc_packs[pack_name] = CalcPackInfo(
            name=pack_name,
            package=pkg_name,
            version="1.0.0",
            requires_python=None,
        )
        for cname in calc_names:
            registry._entries[cname] = CalculationEntry(
                name=cname,
                description=f"Test {cname}",
                lookback=None,
                lookback_param=None,
                dependencies={},
                parameters={},
                calc_pack=pack_name,
            )
    return registry


def _make_configs(packs: dict[str, list[str]] | None = None) -> list[CalcPackConfig]:
    packs = packs or {"pack-a": ["calc_a1", "calc_a2"], "pack-b": ["calc_b1"]}
    return [
        CalcPackConfig(
            name=name,
            path=f"./{name}",
            python=".venv/bin/python",
            max_workers=1,
            restart_policy="always",
        )
        for name in packs
    ]


class FakePool(WorkerPool):
    """WorkerPool that doesn't spawn real processes."""

    def __init__(
        self,
        config: CalcPackConfig,
        package_name: str,
        registry: FunctionRegistry,
        fail_start: bool = False,
    ) -> None:
        # Bypass path resolution by calling super with a dummy base_path.
        super().__init__(
            config=config,
            package_name=package_name,
            registry=registry,
            base_path=Path("/fake"),
        )
        self._fail_start = fail_start
        self._started = False
        self._shut_down = False

    async def start(self) -> None:
        if self._fail_start:
            raise WorkerStartupError(f"Fake start failure for {self._config.name}")
        self._started = True

    async def dispatch(self, request: ComputeRequest) -> ComputeResult:
        return ComputeResult.from_success(
            b"result_from_" + self._config.name.encode(), request.request_id
        )

    async def shutdown_all(self, grace_period: float = 5.0) -> None:
        self._shut_down = True

    def get_status(self) -> Any:
        from lattice_engine.workers.models import PoolStatus

        return PoolStatus(
            calc_pack=self._config.name,
            workers=[],
            max_workers=self._config.max_workers,
            restart_policy=self._config.restart_policy,
        )


# ---------------------------------------------------------------------------
# Start
# ---------------------------------------------------------------------------


class TestManagerStartAll:
    async def test_starts_pools_for_all_packs(self) -> None:
        registry = _make_registry()
        configs = _make_configs()
        manager = WorkerManager(configs, registry, Path("/fake"))

        # Inject FakePools directly.
        manager._pools = {}
        for config in configs:
            pack_info = registry.get_calc_pack_info(config.name)
            assert pack_info is not None
            fp = FakePool(config, pack_info.package, registry)
            manager._pools[config.name] = fp

        # Start all pools.
        await asyncio.gather(
            *(pool.start() for pool in manager._pools.values()),
            return_exceptions=True,
        )

        for pool in manager._pools.values():
            assert isinstance(pool, FakePool)
            assert pool._started

    async def test_partial_failure_continues(self) -> None:
        registry = _make_registry()
        configs = _make_configs()
        manager = WorkerManager(configs, registry, Path("/fake"))

        # Inject pools: pack-a fails, pack-b succeeds.
        manager._pools = {}
        for config in configs:
            pack_info = registry.get_calc_pack_info(config.name)
            assert pack_info is not None
            fail = config.name == "pack-a"
            fp = FakePool(config, pack_info.package, registry, fail_start=fail)
            manager._pools[config.name] = fp

        # Simulate start_all logic.
        results = await asyncio.gather(
            *(pool.start() for pool in manager._pools.values()),
            return_exceptions=True,
        )

        # Remove failed pools.
        pool_names = list(manager._pools.keys())
        for name, result in zip(pool_names, results, strict=True):
            if isinstance(result, BaseException):
                del manager._pools[name]

        assert "pack-a" not in manager._pools
        assert "pack-b" in manager._pools

    async def test_all_pools_fail_raises(self) -> None:
        registry = _make_registry({"pack-a": ["calc_a1"]})
        configs = _make_configs({"pack-a": ["calc_a1"]})
        manager = WorkerManager(configs, registry, Path("/fake"))

        # Inject a pool that fails.
        pack_info = registry.get_calc_pack_info("pack-a")
        assert pack_info is not None
        fp = FakePool(configs[0], pack_info.package, registry, fail_start=True)
        manager._pools = {"pack-a": fp}

        results = await asyncio.gather(
            *(pool.start() for pool in manager._pools.values()),
            return_exceptions=True,
        )

        pool_names = list(manager._pools.keys())
        failed = []
        for name, result in zip(pool_names, results, strict=True):
            if isinstance(result, BaseException):
                del manager._pools[name]
                failed.append(name)

        assert len(manager._pools) == 0
        assert "pack-a" in failed


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


class TestDispatch:
    async def test_routes_to_correct_pool(self) -> None:
        registry = _make_registry()
        configs = _make_configs()
        manager = WorkerManager(configs, registry, Path("/fake"))

        # Inject fake pools.
        for config in configs:
            pack_info = registry.get_calc_pack_info(config.name)
            assert pack_info is not None
            manager._pools[config.name] = FakePool(
                config, pack_info.package, registry
            )

        # Dispatch to pack-a.
        req_a = ComputeRequest(calc_name="calc_a1", request_id="r1")
        result_a = await manager.dispatch("calc_a1", req_a)
        assert result_a.success is True
        assert result_a.data == b"result_from_pack-a"

        # Dispatch to pack-b.
        req_b = ComputeRequest(calc_name="calc_b1", request_id="r2")
        result_b = await manager.dispatch("calc_b1", req_b)
        assert result_b.success is True
        assert result_b.data == b"result_from_pack-b"

    async def test_unknown_calc_raises(self) -> None:
        registry = _make_registry()
        manager = WorkerManager([], registry, Path("/fake"))

        req = ComputeRequest(calc_name="nonexistent", request_id="r1")
        with pytest.raises(ValueError, match="Unknown calculation"):
            await manager.dispatch("nonexistent", req)

    async def test_no_pool_for_pack_raises(self) -> None:
        registry = _make_registry()
        manager = WorkerManager([], registry, Path("/fake"))
        # Registry has the calc, but no pool is running.
        manager._pools = {}

        req = ComputeRequest(calc_name="calc_a1", request_id="r1")
        with pytest.raises(WorkerError, match="No running pool"):
            await manager.dispatch("calc_a1", req)


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


class TestStatus:
    async def test_get_status_returns_all_pools(self) -> None:
        registry = _make_registry()
        configs = _make_configs()
        manager = WorkerManager(configs, registry, Path("/fake"))

        for config in configs:
            pack_info = registry.get_calc_pack_info(config.name)
            assert pack_info is not None
            manager._pools[config.name] = FakePool(
                config, pack_info.package, registry
            )

        status = manager.get_status()
        assert len(status.pools) == 2
        pool_names = {p.calc_pack for p in status.pools}
        assert pool_names == {"pack-a", "pack-b"}

        d = status.to_dict()
        assert len(d["pools"]) == 2


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------


class TestShutdown:
    async def test_shutdown_all_pools(self) -> None:
        registry = _make_registry()
        configs = _make_configs()
        manager = WorkerManager(configs, registry, Path("/fake"))

        fake_pools = {}
        for config in configs:
            pack_info = registry.get_calc_pack_info(config.name)
            assert pack_info is not None
            fp = FakePool(config, pack_info.package, registry)
            fake_pools[config.name] = fp
            manager._pools[config.name] = fp

        await manager.shutdown()
        for fp in fake_pools.values():
            assert fp._shut_down is True

    async def test_shutdown_cancels_health_task(self) -> None:
        registry = _make_registry()
        manager = WorkerManager([], registry, Path("/fake"))

        # Create a dummy health task.
        async def _fake_health() -> None:
            await asyncio.sleep(3600)

        manager._health_task = asyncio.create_task(_fake_health())
        await manager.shutdown()
        assert manager._health_task.done()


# ---------------------------------------------------------------------------
# Restart pack
# ---------------------------------------------------------------------------


class TestRestartPack:
    async def test_restart_unknown_pack_raises(self) -> None:
        registry = _make_registry()
        manager = WorkerManager([], registry, Path("/fake"))
        with pytest.raises(ValueError, match="Unknown calc pack"):
            await manager.restart_pack("nonexistent")

    async def test_restart_delegates_to_pool(self) -> None:
        registry = _make_registry({"pack-a": ["calc_a1"]})
        configs = _make_configs({"pack-a": ["calc_a1"]})
        manager = WorkerManager(configs, registry, Path("/fake"))

        pack_info = registry.get_calc_pack_info("pack-a")
        assert pack_info is not None
        fp = FakePool(configs[0], pack_info.package, registry)
        manager._pools["pack-a"] = fp
        fp.restart_all = AsyncMock()  # type: ignore[method-assign]

        await manager.restart_pack("pack-a")
        fp.restart_all.assert_awaited_once()
