"""add frequency + calendars + source_release_schedule

Step 18: promote frequency to first-class on ``calc_series``, introduce a
DB-seeded ``calendars`` table (per-named-calendar business-day anchors),
and a ``source_release_schedule`` table tracking expected vs actual
release timings per source.

Revision ID: c3d4e5f6a7b8
Revises: b2c3d4e5f6a7
Create Date: 2026-04-19 00:00:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "c3d4e5f6a7b8"
down_revision: Union[str, None] = "b2c3d4e5f6a7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # --- calc_series.frequency ------------------------------------------
    op.add_column(
        "calc_series",
        sa.Column(
            "frequency",
            sa.Text(),
            nullable=False,
            server_default=sa.text("'D'"),
        ),
    )
    op.create_check_constraint(
        "calc_series_frequency_valid",
        "calc_series",
        "frequency IN ('D','W','M','Q','A')",
    )

    # --- calendars (DB-seeded per-name business-day calendar) -----------
    # One row per (calendar_name, date) that IS a business day.  Non-holiday
    # weekdays are absent from the table and resolved by the Calendar service
    # at load time via the default Mon-Fri mask.  Rows here model exceptions
    # (holidays) — typically by ABSENCE for the default weekdays and
    # PRESENCE only for added business days (rare).  The simpler operator
    # model is: store holidays in ``calendar_holidays`` (absence-driven).
    # We go with that: this table holds holidays (non-business-days)
    # explicitly.
    op.create_table(
        "calendar_holidays",
        sa.Column("calendar_name", sa.Text(), nullable=False),
        sa.Column("holiday_date", sa.Date(), nullable=False),
        sa.Column(
            "description",
            sa.Text(),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint(
            "calendar_name", "holiday_date", name="pk_calendar_holidays"
        ),
    )
    op.create_index(
        "idx_calendar_holidays_name",
        "calendar_holidays",
        ["calendar_name"],
    )

    # --- source_release_schedule ----------------------------------------
    op.create_table(
        "source_release_schedule",
        sa.Column(
            "id",
            sa.BigInteger(),
            primary_key=True,
            autoincrement=True,
        ),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("observation_period", sa.Date(), nullable=False),
        sa.Column(
            "expected_release_ts",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "actual_release_ts",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column(
            "grace_period_bd",
            sa.Integer(),
            nullable=True,
        ),
        sa.Column(
            "last_alerted_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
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
        sa.UniqueConstraint(
            "source", "observation_period", name="uq_source_release_obs"
        ),
    )
    op.create_index(
        "idx_source_release_expected",
        "source_release_schedule",
        ["source", "expected_release_ts"],
    )
    op.create_index(
        "idx_source_release_late",
        "source_release_schedule",
        ["source", "expected_release_ts"],
        postgresql_where=sa.text("actual_release_ts IS NULL"),
    )


def downgrade() -> None:
    op.drop_index(
        "idx_source_release_late", table_name="source_release_schedule"
    )
    op.drop_index(
        "idx_source_release_expected", table_name="source_release_schedule"
    )
    op.drop_table("source_release_schedule")
    op.drop_index("idx_calendar_holidays_name", table_name="calendar_holidays")
    op.drop_table("calendar_holidays")
    op.drop_constraint("calc_series_frequency_valid", "calc_series", type_="check")
    op.drop_column("calc_series", "frequency")
