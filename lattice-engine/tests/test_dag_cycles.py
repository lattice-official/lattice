"""Tests for DAG cycle detection."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lattice_engine.dag.errors import CycleDetectedError
from lattice_engine.dag.resolver import DAGResolver
from lattice_engine.registry.models import (
    CalculationEntry,
    DependencySpec,
    ParameterSpec,
)


def _make_registry(*entries: CalculationEntry) -> MagicMock:
    """Build a mock FunctionRegistry from entries."""
    reg = MagicMock()
    lookup = {e.name: e for e in entries}
    reg.get.side_effect = lambda name: lookup.get(name)
    return reg


def _make_core_data() -> MagicMock:
    """Mock CoreDataRegistry that recognises 'market_data:' prefix."""
    cd = MagicMock()
    cd.is_core_data.side_effect = lambda s: ":" in s
    return cd


START = date(2025, 1, 1)
END = date(2025, 12, 31)


class TestCycleDetection:
    def test_direct_cycle(self) -> None:
        """A depends on B, B depends on A."""
        a = CalculationEntry(
            name="A",
            description="",
            lookback=None,
            lookback_param=None,
            dependencies={"x": DependencySpec(source="B", params={})},
            parameters={},
            calc_pack="pack",
        )
        b = CalculationEntry(
            name="B",
            description="",
            lookback=None,
            lookback_param=None,
            dependencies={"x": DependencySpec(source="A", params={})},
            parameters={},
            calc_pack="pack",
        )
        resolver = DAGResolver(_make_registry(a, b), _make_core_data())

        with pytest.raises(CycleDetectedError) as exc_info:
            resolver.resolve("A", {}, START, END)

        # The cycle path should mention both A and B
        assert "A" in str(exc_info.value)
        assert "B" in str(exc_info.value)

    def test_indirect_cycle(self) -> None:
        """A -> B -> C -> A."""
        a = CalculationEntry(
            name="A",
            description="",
            lookback=None,
            lookback_param=None,
            dependencies={"x": DependencySpec(source="B", params={})},
            parameters={},
            calc_pack="pack",
        )
        b = CalculationEntry(
            name="B",
            description="",
            lookback=None,
            lookback_param=None,
            dependencies={"x": DependencySpec(source="C", params={})},
            parameters={},
            calc_pack="pack",
        )
        c = CalculationEntry(
            name="C",
            description="",
            lookback=None,
            lookback_param=None,
            dependencies={"x": DependencySpec(source="A", params={})},
            parameters={},
            calc_pack="pack",
        )
        resolver = DAGResolver(_make_registry(a, b, c), _make_core_data())

        with pytest.raises(CycleDetectedError) as exc_info:
            resolver.resolve("A", {}, START, END)

        assert "A" in str(exc_info.value)
        assert "C" in str(exc_info.value)

    def test_self_reference(self) -> None:
        """A depends on itself."""
        a = CalculationEntry(
            name="A",
            description="",
            lookback=None,
            lookback_param=None,
            dependencies={"x": DependencySpec(source="A", params={})},
            parameters={},
            calc_pack="pack",
        )
        resolver = DAGResolver(_make_registry(a), _make_core_data())

        with pytest.raises(CycleDetectedError):
            resolver.resolve("A", {}, START, END)

    def test_diamond_no_cycle(self) -> None:
        """A -> B, A -> C, B -> D, C -> D.  Not a cycle."""
        d = CalculationEntry(
            name="D",
            description="",
            lookback=None,
            lookback_param=None,
            dependencies={"x": DependencySpec(source="market_data:x", params={})},
            parameters={},
            calc_pack="pack",
        )
        b = CalculationEntry(
            name="B",
            description="",
            lookback=None,
            lookback_param=None,
            dependencies={"x": DependencySpec(source="D", params={})},
            parameters={},
            calc_pack="pack",
        )
        c = CalculationEntry(
            name="C",
            description="",
            lookback=None,
            lookback_param=None,
            dependencies={"x": DependencySpec(source="D", params={})},
            parameters={},
            calc_pack="pack",
        )
        a = CalculationEntry(
            name="A",
            description="",
            lookback=None,
            lookback_param=None,
            dependencies={
                "b": DependencySpec(source="B", params={}),
                "c": DependencySpec(source="C", params={}),
            },
            parameters={},
            calc_pack="pack",
        )
        resolver = DAGResolver(_make_registry(a, b, c, d), _make_core_data())

        # Should NOT raise
        dag = resolver.resolve("A", {}, START, END)
        assert len(dag.nodes) == 5  # A, B, C, D, market_data:x
