"""Add conversation outcomes table.

Revision ID: b8e0f1a2c3d4
Revises: a6b8c0d2e4f6
Create Date: 2026-08-17
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "b8e0f1a2c3d4"
down_revision: str | None = "a6b8c0d2e4f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "conversation_outcomes",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("organisation_id", sa.BigInteger(), nullable=False),
        sa.Column("conversation_id", sa.BigInteger(), nullable=True),
        sa.Column("thread_id", sa.String(length=128), nullable=False),
        sa.Column("channel", sa.String(length=32), nullable=False, server_default="CHAT"),
        sa.Column("outcome_type", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="SUCCESS"),
        sa.Column("summary", sa.Text(), nullable=True),
        sa.Column("appointment_id", sa.BigInteger(), nullable=True),
        sa.Column("handoff_id", sa.BigInteger(), nullable=True),
        sa.Column("failure_code", sa.String(length=64), nullable=True),
        sa.Column("failure_reason", sa.Text(), nullable=True),
        sa.Column("idempotency_key", sa.String(length=180), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["organisation_id"], ["organisations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["conversation_id"], ["ai_conversations.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["appointment_id"], ["appointments.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["handoff_id"], ["human_handoffs.id"], ondelete="SET NULL"),
        sa.CheckConstraint(
            "channel IN ('CHAT', 'BROWSER_VOICE', 'WEBRTC', 'PHONE', 'SMS', 'WHATSAPP')",
            name="valid_outcome_channel",
        ),
        sa.CheckConstraint(
            "outcome_type IN ('BOOKED', 'VIEWED_APPOINTMENT', 'CANCELLED', 'RESCHEDULED', "
            "'INFORMATION_PROVIDED', 'HANDOFF_REQUESTED', 'ABANDONED', 'FAILED', 'NO_ACTION')",
            name="valid_outcome_type",
        ),
        sa.CheckConstraint(
            "status IN ('SUCCESS', 'FAILED', 'ABANDONED', 'IN_PROGRESS')",
            name="valid_outcome_status",
        ),
        sa.UniqueConstraint("idempotency_key", name="uq_conversation_outcomes_idempotency_key"),
    )
    op.create_index("ix_conversation_outcomes_organisation_id", "conversation_outcomes", ["organisation_id"])
    op.create_index("ix_conversation_outcomes_conversation_id", "conversation_outcomes", ["conversation_id"])
    op.create_index("ix_conversation_outcomes_thread_id", "conversation_outcomes", ["thread_id"])
    op.create_index("ix_conversation_outcomes_outcome_type", "conversation_outcomes", ["outcome_type"])
    op.create_index("ix_conversation_outcomes_status", "conversation_outcomes", ["status"])
    op.create_index("ix_conversation_outcomes_appointment_id", "conversation_outcomes", ["appointment_id"])
    op.create_index("ix_conversation_outcomes_handoff_id", "conversation_outcomes", ["handoff_id"])


def downgrade() -> None:
    op.drop_index("ix_conversation_outcomes_handoff_id", table_name="conversation_outcomes")
    op.drop_index("ix_conversation_outcomes_appointment_id", table_name="conversation_outcomes")
    op.drop_index("ix_conversation_outcomes_status", table_name="conversation_outcomes")
    op.drop_index("ix_conversation_outcomes_outcome_type", table_name="conversation_outcomes")
    op.drop_index("ix_conversation_outcomes_thread_id", table_name="conversation_outcomes")
    op.drop_index("ix_conversation_outcomes_conversation_id", table_name="conversation_outcomes")
    op.drop_index("ix_conversation_outcomes_organisation_id", table_name="conversation_outcomes")
    op.drop_table("conversation_outcomes")
