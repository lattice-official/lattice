"""Lattice macro transforms — native calcs every macro desk rebuilds from scratch.

Submodules:

- :mod:`diffs` — yoy, mom, qoq, wow, log_diff, saar (frequency-aware).
- :mod:`seasonal` — stl_seasadj, x13_seasadj.
- :mod:`filters` — hp_trend, hp_cycle, bk_filter, cf_filter.
- :mod:`deflate` — nominal → real.
- :mod:`scaling` — rebase, winsorize.
- :mod:`resampling` — resample (auto up/downsample).
"""
