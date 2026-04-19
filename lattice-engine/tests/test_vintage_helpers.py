"""Tests for :mod:`lattice_engine.execution.vintage` helpers.

Exercise ``collect_upstream_sources`` across core-only, single-level,
and multi-level DAGs, plus ``build_vintage_entries_for_output`` with
per-source obs windows.
"""

from __future__ import annotations

import datetime as dt

from lattice_engine.dag.models import DAGEdge, DAGNode, ResolvedDAG
from lattice_engine.execution.vintage import (
    build_vintage_entries_for_output,
    collect_upstream_sources,
)


def _core(calc_name: str) -> DAGNode:
    return DAGNode(
        id=f"{calc_name}:",
        calc_name=calc_name,
        resolved_params={},
        params_hash="",
        calc_pack="__core__",
        lookback=0,
        is_core_data=True,
    )


def _calc(calc_name: str, lookback: int = 20) -> DAGNode:
    return DAGNode(
        id=f"{calc_name}:h",
        calc_name=calc_name,
        resolved_params={},
        params_hash="h",
        calc_pack="pack",
        lookback=lookback,
        is_core_data=False,
    )


def test_collect_upstream_sources_single_core():
    cpi = _core("econ:CPI")
    dag = ResolvedDAG(
        nodes={cpi.id: cpi},
        edges=[],
        execution_order=[cpi.id],
        root_node_id=cpi.id,
    )
    assert collect_upstream_sources(dag, cpi.id) == ["econ:CPI"]


def test_collect_upstream_sources_two_level_chain():
    cpi = _core("econ:CPI")
    rmean = _calc("rmean_cpi")
    dag = ResolvedDAG(
        nodes={cpi.id: cpi, rmean.id: rmean},
        edges=[DAGEdge(parent_id=rmean.id, child_id=cpi.id, arg_name="source")],
        execution_order=[cpi.id, rmean.id],
        root_node_id=rmean.id,
    )
    assert collect_upstream_sources(dag, rmean.id) == ["econ:CPI"]


def test_collect_upstream_sources_multiple_leaves():
    cpi = _core("econ:CPI")
    ff = _core("market:FEDFUNDS")
    nowcast = _calc("nowcast")
    dag = ResolvedDAG(
        nodes={cpi.id: cpi, ff.id: ff, nowcast.id: nowcast},
        edges=[
            DAGEdge(parent_id=nowcast.id, child_id=cpi.id, arg_name="cpi"),
            DAGEdge(parent_id=nowcast.id, child_id=ff.id, arg_name="rates"),
        ],
        execution_order=[cpi.id, ff.id, nowcast.id],
        root_node_id=nowcast.id,
    )
    assert collect_upstream_sources(dag, nowcast.id) == [
        "econ:CPI", "market:FEDFUNDS",
    ]


def test_collect_upstream_sources_three_level_dag():
    cpi = _core("econ:CPI")
    rmean = _calc("rmean_cpi")
    zscore = _calc("zscore_rmean")
    dag = ResolvedDAG(
        nodes={cpi.id: cpi, rmean.id: rmean, zscore.id: zscore},
        edges=[
            DAGEdge(parent_id=rmean.id, child_id=cpi.id, arg_name="source"),
            DAGEdge(parent_id=zscore.id, child_id=rmean.id, arg_name="source"),
        ],
        execution_order=[cpi.id, rmean.id, zscore.id],
        root_node_id=zscore.id,
    )
    # Should walk through intermediate to find the leaf.
    assert collect_upstream_sources(dag, zscore.id) == ["econ:CPI"]


def test_build_vintage_entries_empty_sources():
    entries = build_vintage_entries_for_output(
        output_dates=[dt.date(2026, 3, 31)],
        source_kds={},
        lookback_cal_days=60,
    )
    assert entries == []


def test_build_vintage_entries_simple():
    """One source, 3 obs in window -> one entry per output date."""
    kd_map = {
        dt.date(2026, 1, 31): dt.date(2026, 2, 15),
        dt.date(2026, 2, 28): dt.date(2026, 3, 15),
        dt.date(2026, 3, 31): dt.date(2026, 4, 15),
    }
    entries = build_vintage_entries_for_output(
        output_dates=[dt.date(2026, 3, 31)],
        source_kds={"econ:CPI": kd_map},
        lookback_cal_days=95,  # ~3 months
    )
    assert len(entries) == 1
    e = entries[0]
    assert e["date"] == dt.date(2026, 3, 31)
    assert e["source"] == "econ:CPI"
    assert e["min_obs"] == dt.date(2026, 1, 31)
    assert e["max_obs"] == dt.date(2026, 3, 31)
    assert e["knowledge_date"] == dt.date(2026, 4, 15)


def test_build_vintage_entries_skips_empty_window():
    """Output date D with no consumed obs from a source -> skip."""
    kd_map = {
        dt.date(2026, 3, 31): dt.date(2026, 4, 15),  # outside window of D=2026-01-15
    }
    entries = build_vintage_entries_for_output(
        output_dates=[dt.date(2026, 1, 15)],
        source_kds={"econ:CPI": kd_map},
        lookback_cal_days=10,
    )
    assert entries == []


def test_build_vintage_entries_multiple_outputs_multiple_sources():
    cpi_kds = {
        dt.date(2026, 1, 31): dt.date(2026, 2, 15),
        dt.date(2026, 2, 28): dt.date(2026, 3, 15),
    }
    ff_kds = {
        dt.date(2026, 2, 28): dt.date(2026, 2, 28),
        dt.date(2026, 3, 15): dt.date(2026, 3, 15),
    }
    entries = build_vintage_entries_for_output(
        output_dates=[dt.date(2026, 2, 28), dt.date(2026, 3, 31)],
        source_kds={"econ:CPI": cpi_kds, "market:FEDFUNDS": ff_kds},
        lookback_cal_days=95,
    )
    # For 2026-02-28 window: CPI 1/31 & 2/28 consumed; FF 2/28 consumed.
    # For 2026-03-31 window: CPI 1/31 & 2/28; FF 2/28 & 3/15.
    # So 4 entries total.
    assert len(entries) == 4
    dates_sources = sorted(
        (e["date"], e["source"]) for e in entries
    )
    assert dates_sources == sorted([
        (dt.date(2026, 2, 28), "econ:CPI"),
        (dt.date(2026, 2, 28), "market:FEDFUNDS"),
        (dt.date(2026, 3, 31), "econ:CPI"),
        (dt.date(2026, 3, 31), "market:FEDFUNDS"),
    ])
