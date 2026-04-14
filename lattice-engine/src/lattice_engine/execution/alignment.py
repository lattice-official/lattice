"""Date alignment for multi-input calculations.

Applies per-dependency alignment before inputs are serialized and
dispatched to workers.
"""

from __future__ import annotations

from collections import defaultdict

import pandas as pd


def apply_alignment(
    inputs: dict[str, pd.Series],
    align_modes: dict[str, str | None],
) -> dict[str, pd.Series]:
    """Apply date alignment to input series.

    Each alignment group operates independently — ``"inner"`` deps are
    not constrained by ``"ffill"`` deps and vice-versa.

    Args:
        inputs: ``{arg_name: series}`` — raw input series.
        align_modes: ``{arg_name: "inner" | "ffill" | None}``.

    Returns:
        ``{arg_name: aligned_series}`` — same keys, aligned values.
    """
    if not inputs:
        return inputs

    # Group arg names by alignment mode
    groups: dict[str | None, list[str]] = defaultdict(list)
    for name, mode in align_modes.items():
        groups[mode].append(name)

    result: dict[str, pd.Series] = {}

    # None group: pass through unchanged
    for name in groups.get(None, []):
        result[name] = inputs[name]

    # "inner" group: intersect indices
    inner_names = groups.get("inner", [])
    if inner_names:
        _apply_inner(inputs, inner_names, result)

    # "ffill" group: union indices with forward-fill
    ffill_names = groups.get("ffill", [])
    if ffill_names:
        _apply_ffill(inputs, ffill_names, result)

    return result


def _apply_inner(
    inputs: dict[str, pd.Series],
    names: list[str],
    result: dict[str, pd.Series],
) -> None:
    """Restrict each series to dates common across all ``inner`` deps."""
    if len(names) == 1:
        # Single dep — inner is a no-op
        result[names[0]] = inputs[names[0]]
        return

    # Compute intersection of all indices
    common_idx = inputs[names[0]].index
    for name in names[1:]:
        common_idx = common_idx.intersection(inputs[name].index)

    for name in names:
        result[name] = inputs[name].reindex(common_idx)


def _apply_ffill(
    inputs: dict[str, pd.Series],
    names: list[str],
    result: dict[str, pd.Series],
) -> None:
    """Reindex each series to the union of dates with forward-fill."""
    if len(names) == 1:
        # Single dep — ffill is a no-op
        result[names[0]] = inputs[names[0]]
        return

    # Compute union of all indices
    union_idx = inputs[names[0]].index
    for name in names[1:]:
        union_idx = union_idx.union(inputs[name].index)
    union_idx = union_idx.sort_values()

    for name in names:
        result[name] = inputs[name].reindex(union_idx, method="ffill")
