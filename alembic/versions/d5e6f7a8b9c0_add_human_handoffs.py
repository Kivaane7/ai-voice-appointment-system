"""add human handoff queue

Revision ID: d5e6f7a8b9c0
Revises: c4e5f6a7b8c9
Create Date: 2026-08-14 00:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "d5e6f7a8b9c0"
down_revision: str | None = "c4e5f6a7b8c9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "human_handoffs",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("organisation_id", sa.BigInteger(), nullable=False),
        sa.Column("conversation_id", sa.BigInteger(), nullable=True),
        sa.Column("thread_id", sa.String(length=80), nullable=False),
        sa.Column("channel", sa.String(length=32), nullable=False),
        sa.Column("reason", sa.String(length=120), nullable=False),
        sa.Column("status", sa.String(length=32), server_default="REQUESTED", nullable=False),
        sa.Column("customer_reference", sa.String(length=80), nullable=True),
        sa.Column("callback_requested", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("context_summary", sa.Text(), nullable=True),
        sa.Column("requested_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("acknowledged_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint(
            "status IN ('REQUESTED', 'ACKNOWLEDGED', 'RESOLVED', 'CANCELLED')",
            name="valid_human_handoff_status",
        ),
        sa.ForeignKeyConstraint(["conversation_id"], ["ai_conversations.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["organisation_id"], ["organisations.id"], ondelete="CASCADE"),
        sa.UniqueConstraint(
            "organisation_id",
            "thread_id",
            "status",
            name="uq_open_handoff_thread_status",
        ),
    )
    op.create_index(op.f("ix_human_handoffs_conversation_id"), "human_handoffs", ["conversation_id"])
    op.create_index(op.f("ix_human_handoffs_organisation_id"), "human_handoffs", ["organisation_id"])
    op.create_index(op.f("ix_human_handoffs_status"), "human_handoffs", ["status"])
    op.create_index(op.f("ix_human_handoffs_thread_id"), "human_handoffs", ["thread_id"])


def downgrade() -> None:
    op.drop_index(op.f("ix_human_handoffs_thread_id"), table_name="human_handoffs")
    op.drop_index(op.f("ix_human_handoffs_status"), table_name="human_handoffs")
    op.drop_index(op.f("ix_human_handoffs_organisation_id"), table_name="human_handoffs")
    op.drop_index(op.f("ix_human_handoffs_conversation_id"), table_name="human_handoffs")
    op.drop_table("human_handoffs")
