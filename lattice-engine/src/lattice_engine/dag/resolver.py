"""DAG Resolver — builds, validates, and annotates the dependency graph."""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import date
from typing import Any

from lattice_sdk.descriptors import Lookback

from lattice_engine.calendars import CalendarRegistry, DEFAULT_CALENDAR
from lattice_engine.core.registry import CoreDataRegistry
from lattice_engine.dag.errors import (
    CycleDetectedError,
    MissingParameterError,
    UnknownCalculationError,
)
from lattice_engine.dag.hashing import compute_params_hash
from lattice_engine.dag.lookback import resolve_window, widen_range
from lattice_engine.dag.models import DAGEdge, DAGNode, ResolvedDAG
from lattice_engine.registry.models import (
    CalculationEntry,
    DependencySpec,
    ParamRef,
    ParameterSpec,
)
from lattice_engine.registry.registry import FunctionRegistry


def _is_calc_reference(value: Any) -> bool:
    """Check if a parameter value is a nested calc reference."""
    return isinstance(value, dict) and "calc" in value and "params" in value


def _coerce_value(value: Any, declared_type: str) -> Any:
    """Coerce a scalar parameter value to its declared type."""
    if declared_type == "int":
        return int(value)
    if declared_type == "float":
        return float(value)
    if declared_type == "bool":
        if isinstance(value, str):
            return value.lower() in ("true", "1", "yes")
        return bool(value)
    # "string" or any other type — return as string
    return str(value)


class DAGResolver:
    """Builds a resolved dependency graph from a calculation request.

    Given a calc name, parameters, and date range the resolver:

    1. Recursively walks dependencies (including nested calc references).
    2. Resolves ``ParamRef`` placeholders with actual values.
    3. Detects cycles.
    4. Topologically sorts for execution order (leaves first).
    5. Propagates lookback windows from root to leaves.
    """

    def __init__(
        self,
        registry: FunctionRegistry,
        core_data: CoreDataRegistry,
        calendars: CalendarRegistry | None = None,
    ) -> None:
        self._registry = registry
        self._core_data = core_data
        self._calendars = calendars

    def resolve(
        self,
        calc_name: str,
        params: dict[str, Any],
        start_date: date,
        end_date: date,
    ) -> ResolvedDAG:
        """Build the full DAG for a calculation request."""
        nodes: dict[str, DAGNode] = {}
        edges: list[DAGEdge] = []

        root_id = self._build_node(calc_name, params, nodes, edges, path=[])
        execution_order = self._topological_sort(nodes, edges)
        self._propagate_lookback(nodes, edges, execution_order, start_date, end_date)

        return ResolvedDAG(
            nodes=nodes,
            edges=edges,
            execution_order=execution_order,
            root_node_id=root_id,
        )

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def _build_node(
        self,
        calc_name: str,
        params: dict[str, Any],
        nodes: dict[str, DAGNode],
        edges: list[DAGEdge],
        path: list[str],
    ) -> str:
        """Recursively build a node and its dependencies.  Returns node id."""

        # Core data leaf?
        if self._core_data.is_core_data(calc_name):
            return self._create_core_data_node(calc_name, nodes)

        # Registry lookup
        entry = self._registry.get(calc_name)
        if entry is None:
            raise UnknownCalculationError(calc_name)

        # Resolve params
        resolved_params = self._resolve_params(entry, params)
        params_hash = compute_params_hash(resolved_params)
        node_id = f"{calc_name}:{params_hash}"

        # Dedup — node already built in an earlier branch
        if node_id in nodes:
            return node_id

        # Cycle detection
        if node_id in path:
            raise CycleDetectedError(path + [node_id])

        # Determine lookback
        lookback = self._resolve_lookback(entry, resolved_params)

        # Create node (ranges set later by propagation)
        node = DAGNode(
            id=node_id,
            calc_name=calc_name,
            resolved_params=resolved_params,
            params_hash=params_hash,
            calc_pack=entry.calc_pack,
            lookback=lookback,
            is_core_data=False,
            frequency=entry.frequency,
        )
        nodes[node_id] = node

        # Process each declared dependency
        for arg_name, dep_spec in entry.dependencies.items():
            child_id, align = self._resolve_dependency(
                dep_spec, resolved_params, nodes, edges, path + [node_id]
            )
            edges.append(
                DAGEdge(
                    parent_id=node_id,
                    child_id=child_id,
                    arg_name=arg_name,
                    align=align,
                )
            )

        return node_id

    def _create_core_data_node(
        self,
        source: str,
        nodes: dict[str, DAGNode],
    ) -> str:
        """Create (or reuse) a core data leaf node.

        Core data series use an empty ``params_hash`` by convention — this
        is the value the ``DataInjectionService`` writes with, so the DAG
        resolver must match it to keep inject-written and engine-fetched
        rows pointing at the same ``calc_series`` row.

        Frequency is pulled from the provider's config (``CoreDataProviderConfig.frequency``)
        so downstream calcs see the correct ``series.attrs['frequency']`` —
        e.g. YoY on a monthly CPI source shifts 12, not 21bd.
        """
        params_hash = ""
        node_id = f"{source}:{params_hash}"
        if node_id not in nodes:
            frequency = self._core_data.get_frequency(source)
            nodes[node_id] = DAGNode(
                id=node_id,
                calc_name=source,
                resolved_params={},
                params_hash=params_hash,
                calc_pack="__core__",
                lookback=Lookback(0, "bd"),
                is_core_data=True,
                frequency=frequency,
            )
        return node_id

    # ------------------------------------------------------------------
    # Parameter resolution
    # ------------------------------------------------------------------

    def _resolve_params(
        self,
        entry: CalculationEntry,
        request_params: dict[str, Any],
    ) -> dict[str, Any]:
        """Substitute ``ParamRef`` placeholders with actual values."""
        resolved: dict[str, Any] = {}
        for name, spec in entry.parameters.items():
            if name not in request_params:
                raise MissingParameterError(name, entry.name)
            value = request_params[name]
            # Nested calc references (dicts) are kept as-is
            if isinstance(value, dict):
                resolved[name] = value
            else:
                resolved[name] = _coerce_value(value, spec.type)
        return resolved

    @staticmethod
    def _resolve_lookback(
        entry: CalculationEntry,
        resolved_params: dict[str, Any],
    ) -> Lookback:
        """Determine the lookback for a calculation.

        Returns a ``Lookback`` (never ``None``) — missing/unset lookbacks
        collapse to ``Lookback(0, "bd")`` for uniform downstream handling.
        ``lookback_param`` values are always interpreted as business days
        (the unit is a declaration-time property, not a runtime one).
        """
        if entry.lookback is not None:
            return entry.lookback
        if entry.lookback_param is not None:
            n = int(resolved_params[entry.lookback_param])
            return Lookback(n, "bd")
        return Lookback(0, "bd")

    # ------------------------------------------------------------------
    # Dependency resolution
    # ------------------------------------------------------------------

    def _resolve_dependency(
        self,
        dep_spec: DependencySpec,
        parent_params: dict[str, Any],
        nodes: dict[str, DAGNode],
        edges: list[DAGEdge],
        path: list[str],
    ) -> tuple[str, str | None]:
        """Resolve a single ``DependencySpec``.

        Returns ``(child_node_id, resolved_align)``.
        """
        # Resolve source
        source = self._resolve_ref(dep_spec.source, parent_params)

        # Resolve alignment
        align = self._resolve_ref(dep_spec.align, parent_params)

        # Resolve dependency params (values may contain ParamRef)
        dep_params = {
            k: self._resolve_ref(v, parent_params)
            for k, v in dep_spec.params.items()
        }

        # Determine child node
        if _is_calc_reference(source):
            # Nested calc reference from API request
            child_id = self._build_node(
                source["calc"], source["params"], nodes, edges, path
            )
        elif isinstance(source, str) and self._core_data.is_core_data(source):
            child_id = self._create_core_data_node(source, nodes)
        elif isinstance(source, str):
            # Named calculation — recurse with dep_params
            child_id = self._build_node(source, dep_params, nodes, edges, path)
        else:
            raise UnknownCalculationError(str(source))

        return child_id, align

    @staticmethod
    def _resolve_ref(value: Any, params: dict[str, Any]) -> Any:
        """If *value* is a ``ParamRef``, substitute from *params*."""
        if isinstance(value, ParamRef):
            return params.get(value.param_name)
        return value

    # ------------------------------------------------------------------
    # Topological sort
    # ------------------------------------------------------------------

    def _topological_sort(
        self,
        nodes: dict[str, DAGNode],
        edges: list[DAGEdge],
    ) -> list[str]:
        """Kahn's algorithm.  Returns node IDs with leaves first."""
        # in-degree: how many parents depend on this node
        in_degree: dict[str, int] = {nid: 0 for nid in nodes}
        children: dict[str, list[str]] = defaultdict(list)

        for edge in edges:
            # parent depends on child — child feeds into parent
            in_degree[edge.parent_id] += 1
            children[edge.child_id].append(edge.parent_id)

        # Start with nodes that have no incoming edges (leaves)
        queue: deque[str] = deque(
            nid for nid, deg in in_degree.items() if deg == 0
        )

        order: list[str] = []
        while queue:
            nid = queue.popleft()
            order.append(nid)
            for parent_id in children[nid]:
                in_degree[parent_id] -= 1
                if in_degree[parent_id] == 0:
                    queue.append(parent_id)

        if len(order) != len(nodes):
            # Safety net — cycle should have been caught in _build_node
            raise CycleDetectedError(
                [nid for nid in nodes if nid not in set(order)]
            )

        return order

    # ------------------------------------------------------------------
    # Lookback propagation
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Calendar lookup
    # ------------------------------------------------------------------

    def _calendar_for(self, node: DAGNode) -> Any:
        """Return the calendar to use for *node*.

        For production the registry is populated at app startup.  When a
        resolver is constructed without a registry (unit tests), fall
        back to an on-the-fly Mon-Fri calendar spanning a wide horizon.
        """
        if self._calendars is not None:
            return self._calendars.get(DEFAULT_CALENDAR)
        # Legacy/test fallback: Mon-Fri over a 20-year window centred on
        # the node's output range.
        from datetime import date as _date
        from lattice_engine.calendars import BusinessDayCalendar
        assert node.output_range is not None
        start_year = node.output_range[0].year - 10
        end_year = node.output_range[1].year + 10
        return BusinessDayCalendar.from_holidays(
            name="__synthetic__",
            holidays=set(),
            start=_date(start_year, 1, 1),
            end=_date(end_year, 12, 31),
        )

    def _propagate_lookback(
        self,
        nodes: dict[str, DAGNode],
        edges: list[DAGEdge],
        execution_order: list[str],
        start_date: date,
        end_date: date,
    ) -> None:
        """Backward pass: expand date ranges from root to leaves."""
        # Root is last in execution order (leaves-first sort)
        root = nodes[execution_order[-1]]
        root.output_range = (start_date, end_date)

        # Walk reverse execution order (root first -> leaves last)
        for node_id in reversed(execution_order):
            node = nodes[node_id]

            # Compute input range by expanding backward by lookback.
            # Uses the named calendar for the node's frequency.  When no
            # CalendarRegistry is wired (legacy tests), fall through to
            # a synthetic Mon-Fri calendar generated on the fly.
            assert node.output_range is not None
            calendar = self._calendar_for(node)
            node.input_range = resolve_window(
                node.output_range,
                node.lookback,
                node.frequency,
                calendar,
            )

            # Set each child's output_range to cover this node's input_range
            for edge in edges:
                if edge.parent_id == node_id:
                    child = nodes[edge.child_id]
                    if child.output_range is None:
                        child.output_range = node.input_range
                    else:
                        child.output_range = widen_range(
                            child.output_range, node.input_range
                        )
