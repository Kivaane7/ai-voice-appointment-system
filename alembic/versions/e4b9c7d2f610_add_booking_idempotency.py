"""Add durable appointment booking idempotency.

Revision ID: e4b9c7d2f610
Revises: c83d5e3a8f21
Create Date: 2026-08-10
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "e4b9c7d2f610"
down_revision: str | None = "c83d5e3a8f21"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add the restart-safe proposal execution identity."""

    op.add_column(
        "appointments",
        sa.Column("booking_idempotency_key", sa.String(length=64), nullable=True),
    )
    op.create_unique_constraint(
        "uq_appointments_booking_idempotency_key",
        "appointments",
        ["booking_idempotency_key"],
    )


def downgrade() -> None:
    """Remove only the idempotency objects owned by this migration."""

    op.drop_constraint(
        "uq_appointments_booking_idempotency_key",
        "appointments",
        type_="unique",
    )
    op.drop_column("appointments", "booking_idempotency_key")
