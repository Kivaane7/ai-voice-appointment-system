"""Add appointment_operations table for cancellation and rescheduling.

Revision ID: a1f2b3c4d5e6
Revises: e4b9c7d2f610
Create Date: 2026-08-10
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "a1f2b3c4d5e6"
down_revision: str | None = "e4b9c7d2f610"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "appointment_operations",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("organisation_id", sa.BigInteger(), nullable=False),
        sa.Column("appointment_id", sa.BigInteger(), nullable=False),
        sa.Column("operation_type", sa.String(length=32), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="PENDING"),
        sa.Column("result_appointment_id", sa.BigInteger(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["organisation_id"], ["organisations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["appointment_id"], ["appointments.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["result_appointment_id"], ["appointments.id"], ondelete="SET NULL"),
        sa.CheckConstraint(
            "operation_type IN ('CANCEL', 'RESCHEDULE')",
            name="valid_appointment_operation_type",
        ),
        sa.CheckConstraint(
            "status IN ('PENDING', 'SUCCEEDED', 'FAILED')",
            name="valid_appointment_operation_status",
        ),
        sa.UniqueConstraint("idempotency_key", name="uq_appointment_operations_idempotency_key"),
    )
    op.create_index("ix_appointment_operations_organisation_id", "appointment_operations", ["organisation_id"])
    op.create_index("ix_appointment_operations_appointment_id", "appointment_operations", ["appointment_id"])
    op.create_index("ix_appointment_operations_result_appointment_id", "appointment_operations", ["result_appointment_id"])


def downgrade() -> None:
    op.drop_index("ix_appointment_operations_result_appointment_id", table_name="appointment_operations")
    op.drop_index("ix_appointment_operations_appointment_id", table_name="appointment_operations")
    op.drop_index("ix_appointment_operations_organisation_id", table_name="appointment_operations")
    op.drop_table("appointment_operations")
