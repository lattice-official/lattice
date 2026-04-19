"""EodStrategy — end-of-day execution mode.

All dates are served from cache.  Gaps are computed via worker
dispatch and cached for future requests.  This is the default
execution mode and the behaviour that existed before live mode
was introduced.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from lattice_engine.dag.models import DAGNode, ResolvedDAG
from lattice_engine.execution.models import NodeComputationLog
from lattice_engine.execution.strategy import ExecutionStrategy


class EodStrategy(ExecutionStrategy):
    """EOD mode: fully historical, cache everything."""

    async def process_core_data_node(
        self,
        node: DAGNode,
        node_outputs: dict[str, pd.Series],
        as_of: date | None = None,
    ) -> NodeComputationLog:
        return await self._process_fully_historical_core_data_node(
            node, node_outputs, as_of=as_of,
        )

    async def process_calc_node(
        self,
        node: DAGNode,
        dag: ResolvedDAG,
        node_outputs: dict[str, pd.Series],
        as_of: date | None = None,
    ) -> NodeComputationLog:
        return await self._process_fully_historical_calc_node(
            node, dag, node_outputs, as_of=as_of,
        )
