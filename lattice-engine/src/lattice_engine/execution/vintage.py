"""Helpers for vintage propagation during calc-node execution (L4b).

At compute time, each calc output row gets per-source vintage metadata
(``knowledge_date``, ``min_obs``, ``max_obs``) stored in
``calc_data_vintage``. The staleness pre-pass later joins these rows with
``source_revision_log`` to find calc dates whose lookback window actually
consumed a newly-revised observation.
"""

from __future__ import annotations

import datetime as dt

from lattice_engine.dag.models import DAGNode, ResolvedDAG


def collect_upstream_sources(dag: ResolvedDAG, node_id: str) -> list[str]:
    """Return the leaf (core-data) source names reachable from *node_id*.

    Walks the DAG via ``parent -> child`` edges to the leaves, collecting
    ``calc_name`` values of nodes where ``is_core_data`` is True. Result
    is sorted and deduplicated.

    Dynamic deps (``Dep(source=Param(...))``) are handled naturally: by
    the time the DAG is resolved, the source has been substituted into
    the appropriate leaf node.
    """
    sources: set[str] = set()
    visited: set[str] = set()
    stack: list[str] = [node_id]
    children_by_parent: dict[str, list[str]] = {}
    for edge in dag.edges:
        children_by_parent.setdefault(edge.parent_id, []).append(edge.child_id)

    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        node = dag.nodes.get(current)
        if node is None:
            continue
        if node.is_core_data:
            sources.add(node.calc_name)
        else:
            stack.extend(children_by_parent.get(current, []))

    return sorted(sources)


def build_vintage_entries_for_output(
    output_dates: list[dt.date],
    source_kds: dict[str, dict[dt.date, dt.date]],
    lookback_cal_days: int,
) -> list[dict[str, object]]:
    """Build per-(output_date, source) vintage entries for a calc's output.

    Args:
        output_dates: The dates produced by the calc (sorted).
        source_kds: ``{source_name: {obs_date: knowledge_date}}`` —
            per-obs kd maps for each upstream leaf source.
        lookback_cal_days: Calendar-day estimate of the calc's lookback
            window (from ``estimate_calendar_days_for_lookback``).

    For each output date ``D`` and each source ``S``:
    * consumed = obs dates in [D - lookback_cal_days, D] that exist in
      ``source_kds[S]``.
    * If non-empty, emit an entry with
      ``knowledge_date = max(kd[o] for o in consumed)``,
      ``min_obs = min(consumed)``,
      ``max_obs = max(consumed)``.
    * If empty, skip (the calc did not consume this source for this D).

    Returns a list of dicts with keys ``date``, ``source``,
    ``knowledge_date``, ``min_obs``, ``max_obs`` — ready for
    :meth:`CacheStore.write_vintage_entries`.
    """
    entries: list[dict[str, object]] = []
    for D in output_dates:
        window_start = D - dt.timedelta(days=lookback_cal_days)
        for source, kd_map in source_kds.items():
            consumed = [o for o in kd_map.keys() if window_start <= o <= D]
            if not consumed:
                continue
            entries.append({
                "date": D,
                "source": source,
                "knowledge_date": max(kd_map[o] for o in consumed),
                "min_obs": min(consumed),
                "max_obs": max(consumed),
            })
    return entries


def describe_vintage_footprint(
    entries: list[dict[str, object]]
) -> dict[str, object]:
    """Summarize vintage entries for logging / diagnostics."""
    if not entries:
        return {"count": 0}
    sources: set[str] = {str(e["source"]) for e in entries}
    return {
        "count": len(entries),
        "sources": sorted(sources),
        "dates_covered": sorted({e["date"] for e in entries}),  # type: ignore[misc]
    }
