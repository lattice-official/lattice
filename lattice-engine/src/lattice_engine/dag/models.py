"""Data models for the resolved dependency graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any


@dataclass
class DAGNode:
    """A single node in the resolved dependency graph.

    NOT frozen — ``input_range`` and ``output_range`` are set *after*
    graph construction during the lookback propagation pass.
    """

    id: str  # f"{calc_name}:{params_hash}"
    calc_name: str
    resolved_params: dict[str, Any]
    params_hash: str
    calc_pack: str
    lookback: int  # resolved (static value or from lookback_param)
    is_core_data: bool
    input_range: tuple[date, date] | None = None  # set by _propagate_lookback
    output_range: tuple[date, date] | None = None  # set by _propagate_lookback

    def to_dict(self) -> dict[str, Any]:
        def _fmt(r: tuple[date, date] | None) -> list[str] | None:
            return [str(r[0]), str(r[1])] if r else None

        return {
            "id": self.id,
            "calc_name": self.calc_name,
            "params": self.resolved_params,
            "params_hash": self.params_hash,
            "calc_pack": self.calc_pack,
            "lookback": self.lookback,
            "is_core_data": self.is_core_data,
            "input_range": _fmt(self.input_range),
            "output_range": _fmt(self.output_range),
        }


@dataclass(frozen=True)
class DAGEdge:
    """A dependency edge: *parent* depends on *child* for a specific argument."""

    parent_id: str  # the node that DEPENDS ON child
    child_id: str  # the node that PROVIDES data
    arg_name: str  # function argument this feeds into
    align: str | None = None  # "inner", "ffill", or None


@dataclass
class ResolvedDAG:
    """Complete resolved dependency graph with execution order."""

    nodes: dict[str, DAGNode]
    edges: list[DAGEdge]
    execution_order: list[str]  # topologically sorted (leaves first)
    root_node_id: str


def dag_to_dict(dag: ResolvedDAG) -> dict[str, Any]:
    """Serialize a resolved DAG for the ``/calculations/{name}/graph`` endpoint."""
    return {
        "nodes": [node.to_dict() for node in dag.nodes.values()],
        "edges": [
            {"from": e.parent_id, "to": e.child_id, "arg": e.arg_name, "align": e.align}
            for e in dag.edges
        ],
        "execution_order": dag.execution_order,
        "root_node_id": dag.root_node_id,
    }
