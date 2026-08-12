"""Add durable appointment reminders.

Revision ID: b7c9d8e1f2a3
Revises: a1f2b3c4d5e6
Create Date: 2026-08-12
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "b7c9d8e1f2a3"
down_revision: str | None = "a1f2b3c4d5e6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "appointment_reminders",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("organisation_id", sa.BigInteger(), nullable=False),
        sa.Column("appointment_id", sa.BigInteger(), nullable=False),
        sa.Column("reminder_type", sa.String(length=64), nullable=False),
        sa.Column("channel", sa.String(length=32), nullable=False),
        sa.Column("scheduled_for", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="PENDING"),
        sa.Column("idempotency_key", sa.String(length=160), nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("failure_reason", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["organisation_id"], ["organisations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["appointment_id"], ["appointments.id"], ondelete="CASCADE"),
        sa.CheckConstraint(
            "reminder_type IN ('APPOINTMENT_START')",
            name="valid_appointment_reminder_type",
        ),
        sa.CheckConstraint(
            "channel IN ('LOG')",
            name="valid_appointment_reminder_channel",
        ),
        sa.CheckConstraint(
            "status IN ('PENDING', 'PROCESSING', 'SENT', 'FAILED', 'SKIPPED', 'CANCELLED')",
            name="valid_appointment_reminder_status",
        ),
        sa.CheckConstraint(
            "attempt_count >= 0",
            name="non_negative_appointment_reminder_attempt_count",
        ),
        sa.UniqueConstraint(
            "idempotency_key",
            name="uq_appointment_reminders_idempotency_key",
        ),
    )
    op.create_index(
        "ix_appointment_reminders_organisation_id",
        "appointment_reminders",
        ["organisation_id"],
    )
    op.create_index(
        "ix_appointment_reminders_appointment_id",
        "appointment_reminders",
        ["appointment_id"],
    )
    op.create_index(
        "ix_appointment_reminders_scheduled_for",
        "appointment_reminders",
        ["scheduled_for"],
    )
    op.create_index(
        "ix_appointment_reminders_status",
        "appointment_reminders",
        ["status"],
    )


def downgrade() -> None:
    op.drop_index("ix_appointment_reminders_status", table_name="appointment_reminders")
    op.drop_index("ix_appointment_reminders_scheduled_for", table_name="appointment_reminders")
    op.drop_index("ix_appointment_reminders_appointment_id", table_name="appointment_reminders")
    op.drop_index("ix_appointment_reminders_organisation_id", table_name="appointment_reminders")
    op.drop_table("appointment_reminders")
