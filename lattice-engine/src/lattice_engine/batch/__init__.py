"""Batch layer — scheduled recompute over catalog-enabled derived series.

Step 14 implements the runner only. The platform ships **no** in-process
scheduler; an external orchestrator (Airflow, Autosys, cron) hits
``POST /batch/trigger`` on the configured cadence. ``catalog_entry`` is
the single source of truth — entries with ``batch_enabled=true`` are the
batch population.
"""

from lattice_engine.batch.models import BatchEntryResult, BatchRunReport
from lattice_engine.batch.runner import BatchRunner

__all__ = ["BatchEntryResult", "BatchRunner", "BatchRunReport"]
