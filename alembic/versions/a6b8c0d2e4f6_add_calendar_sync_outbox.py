"""Add calendar sync outbox.

Revision ID: a6b8c0d2e4f6
Revises: f2a4c6d8e9b1
Create Date: 2026-08-14
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "a6b8c0d2e4f6"
down_revision: str | None = "f2a4c6d8e9b1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "calendar_syncs",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("organisation_id", sa.BigInteger(), nullable=False),
        sa.Column("appointment_id", sa.BigInteger(), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("operation", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="PENDING"),
        sa.Column("external_event_id", sa.String(length=255), nullable=True),
        sa.Column("idempotency_key", sa.String(length=180), nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("requested_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("synced_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["organisation_id"], ["organisations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["appointment_id"], ["appointments.id"], ondelete="CASCADE"),
        sa.CheckConstraint("provider IN ('GOOGLE')", name="valid_calendar_sync_provider"),
        sa.CheckConstraint("operation IN ('CREATE', 'UPDATE', 'CANCEL')", name="valid_calendar_sync_operation"),
        sa.CheckConstraint(
            "status IN ('PENDING', 'PROCESSING', 'SYNCED', 'FAILED', 'SKIPPED', 'CANCELLED')",
            name="valid_calendar_sync_status",
        ),
        sa.CheckConstraint(
            "attempt_count >= 0",
            name="non_negative_calendar_sync_attempt_count",
        ),
        sa.UniqueConstraint("idempotency_key", name="uq_calendar_syncs_idempotency_key"),
    )
    op.create_index("ix_calendar_syncs_organisation_id", "calendar_syncs", ["organisation_id"])
    op.create_index("ix_calendar_syncs_appointment_id", "calendar_syncs", ["appointment_id"])
    op.create_index("ix_calendar_syncs_status", "calendar_syncs", ["status"])
    op.create_index("ix_calendar_syncs_external_event_id", "calendar_syncs", ["external_event_id"])


def downgrade() -> None:
    op.drop_index("ix_calendar_syncs_external_event_id", table_name="calendar_syncs")
    op.drop_index("ix_calendar_syncs_status", table_name="calendar_syncs")
    op.drop_index("ix_calendar_syncs_appointment_id", table_name="calendar_syncs")
    op.drop_index("ix_calendar_syncs_organisation_id", table_name="calendar_syncs")
    op.drop_table("calendar_syncs")
