"""add vintage tracking

Step 16: add ``as_of`` dimension to ``calc_series`` and the vintage-tracking
support tables (``calc_data_vintage``, ``source_revision_log``,
``source_watermark``, ``series_revision_checkpoint``, ``core_data_vintage``).

Backward-compatible: existing rows default ``as_of=NULL`` (latest-tracking).
No data on ``calc_data`` is rewritten. Pre-migration calc rows have no
side-table vintage entry and are therefore never flagged stale by the L4b
pre-pass. They are gradually replaced on read as boundary gaps fill.

Revision ID: a1b2c3d4e5f6
Revises: f4f5e22e7b88
Create Date: 2026-04-18 00:00:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "a1b2c3d4e5f6"
down_revision: Union[str, None] = "f4f5e22e7b88"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # --- calc_series: add ``as_of`` column and rebuild uniqueness ------------
    op.add_column(
        "calc_series",
        sa.Column("as_of", sa.Date(), nullable=True),
    )

    # Drop the old unique constraint (it only covered (calc_name, params_hash))
    # and replace with an expression index that treats NULL as a sentinel date,
    # so (calc_name, params_hash, NULL) is unique too.
    op.drop_constraint("uq_calc_series_name_hash", "calc_series", type_="unique")
    op.execute(
        "CREATE UNIQUE INDEX uq_calc_series_name_hash_asof "
        "ON calc_series (calc_name, params_hash, COALESCE(as_of, '1900-01-01'))"
    )

    # Partial index for the common latest-tracking lookup path.
    op.execute(
        "CREATE INDEX idx_calc_series_latest "
        "ON calc_series (calc_name, params_hash) WHERE as_of IS NULL"
    )

    # --- calc_data_vintage: per-(calc_date, source) vintage -----------------
    op.create_table(
        "calc_data_vintage",
        sa.Column("series_id", sa.Integer(), nullable=False),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("source", sa.String(length=255), nullable=False),
        sa.Column("knowledge_date", sa.Date(), nullable=False),
        sa.Column("min_obs", sa.Date(), nullable=False),
        sa.Column("max_obs", sa.Date(), nullable=False),
        sa.ForeignKeyConstraint(
            ["series_id"], ["calc_series.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("series_id", "date", "source"),
    )
    op.create_index(
        "idx_cdv_source_obs",
        "calc_data_vintage",
        ["source", "min_obs", "max_obs"],
        unique=False,
    )
    op.create_index(
        "idx_cdv_series_source",
        "calc_data_vintage",
        ["series_id", "source"],
        unique=False,
    )

    # --- source_revision_log: append-only event log -------------------------
    op.create_table(
        "source_revision_log",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("source", sa.String(length=255), nullable=False),
        sa.Column("obs_date", sa.Date(), nullable=False),
        sa.Column("knowledge_date", sa.Date(), nullable=False),
        sa.Column(
            "event_ts",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "idx_srl_source_event_ts",
        "source_revision_log",
        ["source", "event_ts"],
        unique=False,
    )
    op.create_index(
        "idx_srl_source_obs",
        "source_revision_log",
        ["source", "obs_date"],
        unique=False,
    )

    # --- source_watermark: fast-path per-source watermark -------------------
    op.create_table(
        "source_watermark",
        sa.Column("source", sa.String(length=255), nullable=False),
        sa.Column("watermark", sa.Date(), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("source"),
    )

    # --- series_revision_checkpoint: per-series cursor into revision log ---
    op.create_table(
        "series_revision_checkpoint",
        sa.Column("series_id", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(length=255), nullable=False),
        sa.Column("last_event_ts", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["series_id"], ["calc_series.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("series_id", "source"),
    )

    # --- core_data_vintage: built-in vintage store --------------------------
    op.create_table(
        "core_data_vintage",
        sa.Column("source", sa.String(length=255), nullable=False),
        sa.Column("observation_date", sa.Date(), nullable=False),
        sa.Column("knowledge_date", sa.Date(), nullable=False),
        sa.Column("value", sa.Double(), nullable=False),
        sa.Column("source_revision_id", sa.String(length=255), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("source", "observation_date", "knowledge_date"),
    )
    op.create_index(
        "idx_cdv_source_kd",
        "core_data_vintage",
        ["source", "knowledge_date"],
        unique=False,
    )
    op.execute(
        "CREATE INDEX idx_cdv_source_obs_kd "
        "ON core_data_vintage (source, observation_date, knowledge_date DESC)"
    )


def downgrade() -> None:
    # core_data_vintage
    op.execute("DROP INDEX IF EXISTS idx_cdv_source_obs_kd")
    op.drop_index("idx_cdv_source_kd", table_name="core_data_vintage")
    op.drop_table("core_data_vintage")

    # series_revision_checkpoint
    op.drop_table("series_revision_checkpoint")

    # source_watermark
    op.drop_table("source_watermark")

    # source_revision_log
    op.drop_index("idx_srl_source_obs", table_name="source_revision_log")
    op.drop_index("idx_srl_source_event_ts", table_name="source_revision_log")
    op.drop_table("source_revision_log")

    # calc_data_vintage
    op.drop_index("idx_cdv_series_source", table_name="calc_data_vintage")
    op.drop_index("idx_cdv_source_obs", table_name="calc_data_vintage")
    op.drop_table("calc_data_vintage")

    # calc_series rollback: drop replacement indexes, restore old constraint.
    op.execute("DROP INDEX IF EXISTS idx_calc_series_latest")
    op.execute("DROP INDEX IF EXISTS uq_calc_series_name_hash_asof")
    op.create_unique_constraint(
        "uq_calc_series_name_hash", "calc_series", ["calc_name", "params_hash"]
    )
    op.drop_column("calc_series", "as_of")
