"""Add reminder delivery metadata and notification channels.

Revision ID: f2a4c6d8e9b1
Revises: d5e6f7a8b9c0
Create Date: 2026-08-14
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "f2a4c6d8e9b1"
down_revision: str | None = "d5e6f7a8b9c0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint(
        "valid_appointment_reminder_channel",
        "appointment_reminders",
        type_="check",
    )
    op.add_column(
        "appointment_reminders",
        sa.Column("provider", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "appointment_reminders",
        sa.Column("provider_message_id", sa.String(length=255), nullable=True),
    )
    op.create_check_constraint(
        "valid_appointment_reminder_channel",
        "appointment_reminders",
        "channel IN ('LOG', 'SMS', 'EMAIL')",
    )


def downgrade() -> None:
    op.drop_constraint(
        "valid_appointment_reminder_channel",
        "appointment_reminders",
        type_="check",
    )
    op.drop_column("appointment_reminders", "provider_message_id")
    op.drop_column("appointment_reminders", "provider")
    op.create_check_constraint(
        "valid_appointment_reminder_channel",
        "appointment_reminders",
        "channel IN ('LOG')",
    )
