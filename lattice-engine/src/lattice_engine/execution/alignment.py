"""Date alignment for multi-input calculations.

Applies per-dependency alignment before inputs are serialized and
dispatched to workers.

Step 18 expanded alignment from ``inner``/``ffill`` to four modes that
understand producer/consumer frequency mismatch:

- ``inner``              — intersection of all aligned series' indices.
- ``asof``               — backward-fill producer onto the consumer index
                           (``merge_asof`` semantics).  Preferred when the
                           producer is lower-frequency than the consumer
                           (e.g. daily calc reading monthly CPI).
- ``upsample:ffill``     — reindex producer onto the consumer's higher-
                           frequency index with ``method="ffill"``.
- ``downsample:last``    — resample producer to the consumer's lower
                           frequency, taking the last observation per
                           target period.

The consumer index is derived from the ``inner``-mode siblings.  When no
``inner`` series are present the execution layer is expected to promote
one (typically the calc's own-frequency input) via an explicit
``align="inner"`` on the SDK side — otherwise we raise
:class:`AlignmentRequiredError`.
"""

from __future__ import annotations

from collections import defaultdict

import pandas as pd


class AlignmentRequiredError(ValueError):
    """Raised when a non-``inner`` alignment mode cannot find a consumer index.

    Caused by a DAG whose inputs all declare ``asof`` / ``upsample`` /
    ``downsample`` (nothing pins the target index) or by a freq-mismatched
    pair of inputs with no ``align=`` declared.  The resolution is to add
    ``align="inner"`` to at least one dep (the one whose frequency defines
    the consumer's output cadence).
    """


def apply_alignment(
    inputs: dict[str, pd.Series],
    align_modes: dict[str, str | None],
) -> dict[str, pd.Series]:
    """Apply date alignment to input series.

    Args:
        inputs: ``{arg_name: series}`` — raw input series.
        align_modes: ``{arg_name: mode}`` — alignment mode per dep.  ``None``
            is treated identically to ``"inner"`` when any sibling declares
            a non-trivial mode, otherwise the series is passed through
            unchanged.

    Returns:
        ``{arg_name: aligned_series}`` — same keys, aligned values.
    """
    if not inputs:
        return inputs

    # Pure pass-through when no one declared alignment.
    if all(mode is None for mode in align_modes.values()):
        return dict(inputs)

    # Group arg names by alignment mode.  ``None`` collapses into ``inner``
    # whenever a non-trivial mode is present (so the default "just works"
    # for freq-matched DAGs).
    groups: dict[str, list[str]] = defaultdict(list)
    for name, mode in align_modes.items():
        effective = mode or "inner"
        groups[effective].append(name)

    inner_names = groups.get("inner", [])

    # Derive consumer index from inner-mode siblings.
    consumer_idx: pd.Index | None = None
    if inner_names:
        consumer_idx = inputs[inner_names[0]].index
        for name in inner_names[1:]:
            consumer_idx = consumer_idx.intersection(inputs[name].index)

    result: dict[str, pd.Series] = {}

    # Inner group: reindex onto the intersection.
    for name in inner_names:
        if consumer_idx is None:
            result[name] = inputs[name]
        else:
            result[name] = inputs[name].reindex(consumer_idx)

    # Asof / upsample / downsample all need a consumer index.
    non_inner = [
        (name, mode)
        for mode, names in groups.items()
        for name in names
        if mode != "inner"
    ]
    if non_inner and consumer_idx is None:
        raise AlignmentRequiredError(
            "alignment modes "
            f"{sorted({m for _, m in non_inner})} require at least one "
            "input with align='inner' to define the consumer index. "
            "Declare align='inner' on the dep whose frequency defines the "
            "calc's output cadence."
        )

    for name, mode in non_inner:
        series = inputs[name]
        if mode == "asof" or mode == "upsample:ffill":
            # Backward-fill producer onto consumer index.  merge_asof
            # semantics: for each target d, carry forward the last
            # observation with date <= d.
            assert consumer_idx is not None
            result[name] = series.reindex(consumer_idx, method="ffill")
        elif mode == "downsample:last":
            assert consumer_idx is not None
            # Bucket producer by the consumer's index and take the last
            # observation per bucket.  For each target date t_i we keep
            # the last producer point with date in (t_{i-1}, t_i].
            result[name] = _downsample_last(series, consumer_idx)
        else:
            raise ValueError(f"unknown align mode: {mode!r}")

    return result


def _downsample_last(series: pd.Series, consumer_idx: pd.Index) -> pd.Series:
    """Take the last producer value within each consumer-index bucket.

    Buckets are defined as ``(t_{i-1}, t_i]`` with an open-left lower bound
    of ``-inf`` for the first bucket.  Empty buckets become ``NaN``.
    """
    if consumer_idx.empty:
        return pd.Series([], index=consumer_idx, dtype=series.dtype)
    sorted_idx = consumer_idx.sort_values()
    bins = sorted_idx
    # ``searchsorted`` with side='right' on sorted producer dates tells us
    # which bucket each producer point belongs to.
    prod_sorted = series.sort_index()
    buckets = bins.searchsorted(prod_sorted.index, side="left")
    out: dict = {t: float("nan") for t in sorted_idx}
    # Walk producer points in order; each point overwrites the bucket it
    # lands in, leaving "last seen" by the end.
    for bucket_pos, value in zip(buckets, prod_sorted.values):
        if bucket_pos >= len(sorted_idx):
            continue
        out[sorted_idx[bucket_pos]] = value
    return pd.Series(out).reindex(consumer_idx)
