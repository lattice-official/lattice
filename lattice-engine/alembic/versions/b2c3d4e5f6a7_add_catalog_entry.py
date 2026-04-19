"""add catalog_entry table

Step 14 / 17: introduce ``catalog_entry`` as the unified registry of derived
series and raw core-data sources, plus the per-entry batch recompute config
that the batch layer reads.

This migration ships the *full* Step 17 schema (dimensions, canonical
partial-unique index, tags GIN) so Step 17 can land its REST surface and
SDK without another migration. Step 14 only writes/reads the batch_*,
last_batch_run_*, and core (symbol/kind/calc/params/source) columns.

Revision ID: b2c3d4e5f6a7
Revises: a1b2c3d4e5f6
Create Date: 2026-04-19 00:00:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID


revision: str = "b2c3d4e5f6a7"
down_revision: Union[str, None] = "a1b2c3d4e5f6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute('CREATE EXTENSION IF NOT EXISTS "pgcrypto"')

    op.create_table(
        "catalog_entry",
        sa.Column(
            "id",
            UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("symbol", sa.Text(), nullable=False, unique=True),
        sa.Column("kind", sa.Text(), nullable=False),
        # Derived
        sa.Column("calc", sa.Text(), nullable=True),
        sa.Column("params", JSONB(), nullable=True),
        # Raw
        sa.Column("source", sa.Text(), nullable=True),
        # Step 17 dimensions (NULL-able now; populated when Step 17 ships)
        sa.Column("country", sa.Text(), nullable=True),
        sa.Column("concept", sa.Text(), nullable=True),
        sa.Column("frequency", sa.Text(), nullable=True),
        sa.Column("unit", sa.Text(), nullable=True),
        sa.Column(
            "canonical",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "tags",
            JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        # Step 14 batch fields
        sa.Column(
            "batch_enabled",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column("batch_history_depth", sa.Integer(), nullable=True),
        sa.Column("batch_history_start", sa.Date(), nullable=True),
        sa.Column("batch_schedule_cron", sa.Text(), nullable=True),
        sa.Column("last_batch_run_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_batch_run_status", sa.Text(), nullable=True),
        sa.Column("last_batch_run_error", sa.Text(), nullable=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "kind IN ('raw', 'derived')",
            name="catalog_entry_kind_valid",
        ),
        sa.CheckConstraint(
            "(kind = 'raw'     AND source IS NOT NULL "
            "                  AND calc IS NULL "
            "                  AND params IS NULL) OR "
            "(kind = 'derived' AND calc IS NOT NULL "
            "                  AND params IS NOT NULL "
            "                  AND source IS NULL)",
            name="catalog_entry_kind_fields",
        ),
        sa.CheckConstraint(
            "batch_history_depth IS NULL OR batch_history_start IS NULL",
            name="catalog_entry_batch_history_one_of",
        ),
        sa.CheckConstraint(
            "NOT batch_enabled "
            "OR batch_history_depth IS NOT NULL "
            "OR batch_history_start IS NOT NULL",
            name="catalog_entry_batch_enabled_needs_history",
        ),
        sa.CheckConstraint(
            "kind = 'derived' OR NOT batch_enabled",
            name="catalog_entry_raw_not_batch_enabled",
        ),
    )

    op.create_index(
        "idx_catalog_entry_dims",
        "catalog_entry",
        ["country", "concept", "frequency"],
    )
    op.execute(
        "CREATE INDEX idx_catalog_entry_tags_gin "
        "ON catalog_entry USING GIN (tags)"
    )
    op.execute(
        "CREATE UNIQUE INDEX uq_catalog_entry_canonical "
        "ON catalog_entry (country, concept, frequency) "
        "WHERE canonical = true"
    )
    op.execute(
        "CREATE INDEX idx_catalog_entry_batch_enabled "
        "ON catalog_entry (batch_enabled) WHERE batch_enabled = true"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_catalog_entry_batch_enabled")
    op.execute("DROP INDEX IF EXISTS uq_catalog_entry_canonical")
    op.execute("DROP INDEX IF EXISTS idx_catalog_entry_tags_gin")
    op.drop_index("idx_catalog_entry_dims", table_name="catalog_entry")
    op.drop_table("catalog_entry")
