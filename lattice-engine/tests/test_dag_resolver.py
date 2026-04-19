"""Integration tests for the DAG Resolver."""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import MagicMock

import pytest

from lattice_sdk.descriptors import Lookback

from lattice_engine.dag.errors import (
    MissingParameterError,
    UnknownCalculationError,
)
from lattice_engine.dag.hashing import compute_params_hash
from lattice_engine.dag.models import dag_to_dict
from lattice_engine.dag.resolver import DAGResolver
from lattice_engine.registry.models import (
    CalculationEntry,
    DependencySpec,
    ParamRef,
    ParameterSpec,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_registry(*entries: CalculationEntry) -> MagicMock:
    reg = MagicMock()
    lookup = {e.name: e for e in entries}
    reg.get.side_effect = lambda name: lookup.get(name)
    return reg


def _make_core_data() -> MagicMock:
    cd = MagicMock()
    cd.is_core_data.side_effect = lambda s: ":" in s
    return cd


START = date(2025, 1, 1)
END = date(2025, 12, 31)

# ---------------------------------------------------------------------------
# Sample registry entries
# ---------------------------------------------------------------------------

ROLLING_MEAN = CalculationEntry(
    name="rolling_mean",
    description="Rolling mean",
    lookback=None,
    lookback_param="window",
    dependencies={
        "data": DependencySpec(source=ParamRef("source"), params={}),
    },
    parameters={
        "source": ParameterSpec(type="string", required=True),
        "window": ParameterSpec(type="int", required=True),
    },
    calc_pack="lattice-transforms",
)

ZSCORE = CalculationEntry(
    name="zscore",
    description="Z-score",
    lookback=None,
    lookback_param="window",
    dependencies={
        "data": DependencySpec(source=ParamRef("source"), params={}),
    },
    parameters={
        "source": ParameterSpec(type="string", required=True),
        "window": ParameterSpec(type="int", required=True),
    },
    calc_pack="lattice-transforms",
)

SPREAD = CalculationEntry(
    name="spread",
    description="Spread between two series",
    lookback=None,
    lookback_param=None,
    dependencies={
        "long_rate": DependencySpec(
            source=ParamRef("long"), params={}, align="inner"
        ),
        "short_rate": DependencySpec(
            source=ParamRef("short"), params={}, align="inner"
        ),
    },
    parameters={
        "long": ParameterSpec(type="string", required=True),
        "short": ParameterSpec(type="string", required=True),
    },
    calc_pack="test-pack",
)


STATIC_LOOKBACK = CalculationEntry(
    name="static_lb",
    description="Calc with static lookback",
    lookback=10,
    lookback_param=None,
    dependencies={
        "data": DependencySpec(source="market_data:x", params={}),
    },
    parameters={},
    calc_pack="pack",
)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSimpleDAG:
    """2-node DAG: calc + core data leaf."""

    def test_two_node_dag(self) -> None:
        resolver = DAGResolver(
            _make_registry(ROLLING_MEAN), _make_core_data()
        )
        dag = resolver.resolve(
            "rolling_mean",
            {"source": "market_data:swap_10y", "window": 20},
            START,
            END,
        )

        assert len(dag.nodes) == 2
        assert len(dag.edges) == 1
        assert len(dag.execution_order) == 2

        # Root is the rolling_mean node
        root = dag.nodes[dag.root_node_id]
        assert root.calc_name == "rolling_mean"
        assert root.is_core_data is False
        assert root.lookback == Lookback(20, "bd")
        assert root.calc_pack == "lattice-transforms"

        # Leaf is the core data node
        leaf_id = dag.execution_order[0]
        leaf = dag.nodes[leaf_id]
        assert leaf.calc_name == "market_data:swap_10y"
        assert leaf.is_core_data is True
        assert leaf.lookback == Lookback(0, "bd")

    def test_execution_order_leaf_first(self) -> None:
        resolver = DAGResolver(
            _make_registry(ROLLING_MEAN), _make_core_data()
        )
        dag = resolver.resolve(
            "rolling_mean",
            {"source": "market_data:swap_10y", "window": 20},
            START,
            END,
        )

        # Leaf must come before root
        leaf_idx = dag.execution_order.index(
            next(
                nid
                for nid, n in dag.nodes.items()
                if n.is_core_data
            )
        )
        root_idx = dag.execution_order.index(dag.root_node_id)
        assert leaf_idx < root_idx


class TestNestedCalcReference:
    """3-node chain via nested calc reference in API params."""

    def test_three_node_chain(self) -> None:
        resolver = DAGResolver(
            _make_registry(ZSCORE, ROLLING_MEAN), _make_core_data()
        )
        dag = resolver.resolve(
            "zscore",
            {
                "source": {
                    "calc": "rolling_mean",
                    "params": {
                        "source": "market_data:swap_10y",
                        "window": 20,
                    },
                },
                "window": 60,
            },
            START,
            END,
        )

        assert len(dag.nodes) == 3  # zscore, rolling_mean, market_data
        assert len(dag.edges) == 2

        # Execution order: leaf, rolling_mean, zscore
        names = [dag.nodes[nid].calc_name for nid in dag.execution_order]
        assert names.index("market_data:swap_10y") < names.index("rolling_mean")
        assert names.index("rolling_mean") < names.index("zscore")


class TestParamResolution:
    def test_param_ref_resolved(self) -> None:
        resolver = DAGResolver(
            _make_registry(ROLLING_MEAN), _make_core_data()
        )
        dag = resolver.resolve(
            "rolling_mean",
            {"source": "market_data:swap_10y", "window": 20},
            START,
            END,
        )
        root = dag.nodes[dag.root_node_id]
        assert root.resolved_params == {
            "source": "market_data:swap_10y",
            "window": 20,
        }

    def test_missing_param_raises(self) -> None:
        resolver = DAGResolver(
            _make_registry(ROLLING_MEAN), _make_core_data()
        )
        with pytest.raises(MissingParameterError) as exc_info:
            resolver.resolve("rolling_mean", {"source": "market_data:x"}, START, END)
        assert exc_info.value.param_name == "window"
        assert exc_info.value.calc_name == "rolling_mean"

    def test_int_coercion(self) -> None:
        resolver = DAGResolver(
            _make_registry(ROLLING_MEAN), _make_core_data()
        )
        dag = resolver.resolve(
            "rolling_mean",
            {"source": "market_data:swap_10y", "window": "20"},
            START,
            END,
        )
        root = dag.nodes[dag.root_node_id]
        assert root.resolved_params["window"] == 20
        assert isinstance(root.resolved_params["window"], int)


class TestUnknownCalc:
    def test_unknown_root(self) -> None:
        resolver = DAGResolver(_make_registry(), _make_core_data())
        with pytest.raises(UnknownCalculationError) as exc_info:
            resolver.resolve("nonexistent", {}, START, END)
        assert exc_info.value.calc_name == "nonexistent"

    def test_unknown_dependency(self) -> None:
        entry = CalculationEntry(
            name="A",
            description="",
            lookback=None,
            lookback_param=None,
            dependencies={"x": DependencySpec(source="nonexistent", params={})},
            parameters={},
            calc_pack="pack",
        )
        resolver = DAGResolver(_make_registry(entry), _make_core_data())
        with pytest.raises(UnknownCalculationError):
            resolver.resolve("A", {}, START, END)


class TestNodeDedup:
    """Two parents share the same dependency -> single node."""

    def test_shared_child(self) -> None:
        child = CalculationEntry(
            name="child",
            description="",
            lookback=None,
            lookback_param=None,
            dependencies={
                "data": DependencySpec(source="market_data:x", params={}),
            },
            parameters={},
            calc_pack="pack",
        )
        parent = CalculationEntry(
            name="parent",
            description="",
            lookback=None,
            lookback_param=None,
            dependencies={
                "a": DependencySpec(source="child", params={}),
                "b": DependencySpec(source="child", params={}),
            },
            parameters={},
            calc_pack="pack",
        )
        resolver = DAGResolver(
            _make_registry(parent, child), _make_core_data()
        )
        dag = resolver.resolve("parent", {}, START, END)

        # child + market_data:x + parent = 3 nodes, not 4
        assert len(dag.nodes) == 3
        # But 2 edges from parent (a, b) + 1 edge from child = 3
        assert len(dag.edges) == 3


class TestLookbackPropagation:
    def test_static_lookback(self) -> None:
        resolver = DAGResolver(
            _make_registry(STATIC_LOOKBACK), _make_core_data()
        )
        dag = resolver.resolve("static_lb", {}, START, END)

        root = dag.nodes[dag.root_node_id]
        assert root.output_range == (START, END)
        assert root.input_range is not None
        # 10 business days back from 2025-01-01 (Wed) on a Mon-Fri calendar
        # = 2024-12-18 (Wed).
        assert root.input_range == (date(2024, 12, 18), END)

        # Core data leaf output should cover root's input
        leaf_id = dag.execution_order[0]
        leaf = dag.nodes[leaf_id]
        assert leaf.output_range is not None
        assert leaf.output_range[0] <= root.input_range[0]
        assert leaf.output_range[1] >= root.input_range[1]

    def test_lookback_param(self) -> None:
        resolver = DAGResolver(
            _make_registry(ROLLING_MEAN), _make_core_data()
        )
        dag = resolver.resolve(
            "rolling_mean",
            {"source": "market_data:swap_10y", "window": 20},
            START,
            END,
        )
        root = dag.nodes[dag.root_node_id]
        assert root.lookback == Lookback(20, "bd")
        # 20 bd back from 2025-01-01 (Wed) = 2024-12-04 (Wed).
        assert root.input_range == (date(2024, 12, 4), END)

    def test_lookback_stacking(self) -> None:
        """zscore(rolling_mean(...)) — lookbacks stack."""
        resolver = DAGResolver(
            _make_registry(ZSCORE, ROLLING_MEAN), _make_core_data()
        )
        dag = resolver.resolve(
            "zscore",
            {
                "source": {
                    "calc": "rolling_mean",
                    "params": {
                        "source": "market_data:swap_10y",
                        "window": 20,
                    },
                },
                "window": 60,
            },
            START,
            END,
        )

        zscore_node = dag.nodes[dag.root_node_id]
        assert zscore_node.lookback == Lookback(60, "bd")

        rm_id = next(
            nid
            for nid, n in dag.nodes.items()
            if n.calc_name == "rolling_mean"
        )
        rm_node = dag.nodes[rm_id]
        assert rm_node.lookback == Lookback(20, "bd")

        # rolling_mean's output must cover zscore's input
        assert rm_node.output_range is not None
        assert zscore_node.input_range is not None
        assert rm_node.output_range[0] <= zscore_node.input_range[0]
        assert rm_node.output_range[1] >= zscore_node.input_range[1]

        # The leaf must cover rolling_mean's input
        leaf_id = dag.execution_order[0]
        leaf = dag.nodes[leaf_id]
        assert leaf.output_range is not None
        assert rm_node.input_range is not None
        assert leaf.output_range[0] <= rm_node.input_range[0]


class TestAlignment:
    def test_align_on_edge(self) -> None:
        resolver = DAGResolver(
            _make_registry(SPREAD), _make_core_data()
        )
        dag = resolver.resolve(
            "spread",
            {"long": "market_data:swap_10y", "short": "market_data:swap_2y"},
            START,
            END,
        )

        root_edges = [e for e in dag.edges if e.parent_id == dag.root_node_id]
        assert len(root_edges) == 2
        for edge in root_edges:
            assert edge.align == "inner"

    def test_align_none_default(self) -> None:
        resolver = DAGResolver(
            _make_registry(ROLLING_MEAN), _make_core_data()
        )
        dag = resolver.resolve(
            "rolling_mean",
            {"source": "market_data:swap_10y", "window": 20},
            START,
            END,
        )

        edge = dag.edges[0]
        assert edge.align is None

    def test_align_param_ref_resolved(self) -> None:
        entry = CalculationEntry(
            name="dynamic_align",
            description="",
            lookback=None,
            lookback_param=None,
            dependencies={
                "data": DependencySpec(
                    source="market_data:x",
                    params={},
                    align=ParamRef("align_mode"),
                ),
            },
            parameters={
                "align_mode": ParameterSpec(type="string", required=True),
            },
            calc_pack="pack",
        )
        resolver = DAGResolver(_make_registry(entry), _make_core_data())
        dag = resolver.resolve(
            "dynamic_align", {"align_mode": "ffill"}, START, END
        )

        edge = dag.edges[0]
        assert edge.align == "ffill"


class TestDagToDict:
    def test_serialization(self) -> None:
        resolver = DAGResolver(
            _make_registry(ROLLING_MEAN), _make_core_data()
        )
        dag = resolver.resolve(
            "rolling_mean",
            {"source": "market_data:swap_10y", "window": 20},
            START,
            END,
        )
        result = dag_to_dict(dag)

        assert "nodes" in result
        assert "edges" in result
        assert "execution_order" in result
        assert "root_node_id" in result
        assert len(result["nodes"]) == 2
        assert len(result["edges"]) == 1

        # Verify serialized edge has align field
        edge = result["edges"][0]
        assert "align" in edge


class TestCoreDataLeaf:
    def test_core_data_detected(self) -> None:
        resolver = DAGResolver(
            _make_registry(ROLLING_MEAN), _make_core_data()
        )
        dag = resolver.resolve(
            "rolling_mean",
            {"source": "market_data:swap_10y", "window": 20},
            START,
            END,
        )

        leaf = next(n for n in dag.nodes.values() if n.is_core_data)
        assert leaf.calc_name == "market_data:swap_10y"
        assert leaf.calc_pack == "__core__"
        assert leaf.lookback == Lookback(0, "bd")
        assert leaf.resolved_params == {}

    def test_core_data_as_root(self) -> None:
        """Requesting a core data source directly."""
        resolver = DAGResolver(_make_registry(), _make_core_data())
        dag = resolver.resolve("market_data:swap_10y", {}, START, END)

        assert len(dag.nodes) == 1
        root = dag.nodes[dag.root_node_id]
        assert root.is_core_data is True
        assert root.output_range == (START, END)


class TestZeroDepCalc:
    def test_no_dependencies(self) -> None:
        entry = CalculationEntry(
            name="constant",
            description="Returns a constant",
            lookback=None,
            lookback_param=None,
            dependencies={},
            parameters={"value": ParameterSpec(type="float", required=True)},
            calc_pack="pack",
        )
        resolver = DAGResolver(_make_registry(entry), _make_core_data())
        dag = resolver.resolve("constant", {"value": 42.0}, START, END)

        assert len(dag.nodes) == 1
        assert len(dag.edges) == 0
        root = dag.nodes[dag.root_node_id]
        assert root.resolved_params == {"value": 42.0}
