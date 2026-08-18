"""Add durable browser voice session observability.

Revision ID: e8f1a2b3c4d5
Revises: b8e0f1a2c3d4
Create Date: 2026-08-18
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "e8f1a2b3c4d5"
down_revision: str | None = "b8e0f1a2c3d4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "voice_sessions",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("organisation_id", sa.BigInteger(), nullable=False),
        sa.Column("conversation_id", sa.BigInteger(), nullable=True),
        sa.Column("final_outcome_id", sa.BigInteger(), nullable=True),
        sa.Column("voice_session_id", sa.String(length=80), nullable=False),
        sa.Column("thread_id", sa.String(length=128), nullable=True),
        sa.Column("channel", sa.String(length=32), nullable=False, server_default="WEBRTC"),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="IDLE"),
        sa.Column("interruption_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column("failure_category", sa.String(length=64), nullable=True),
        sa.Column("failure_message", sa.Text(), nullable=True),
        sa.Column("speech_end_to_transcript_ms", sa.Float(), nullable=True),
        sa.Column("transcript_to_agent_response_ms", sa.Float(), nullable=True),
        sa.Column("agent_response_to_first_audio_ms", sa.Float(), nullable=True),
        sa.Column("speech_end_to_first_audio_ms", sa.Float(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["organisation_id"], ["organisations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["conversation_id"], ["ai_conversations.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["final_outcome_id"], ["conversation_outcomes.id"], ondelete="SET NULL"),
        sa.CheckConstraint(
            "channel IN ('WEBRTC', 'BROWSER_VOICE')",
            name="valid_voice_session_channel",
        ),
        sa.CheckConstraint(
            "status IN ('IDLE', 'LISTENING', 'TRANSCRIBING', 'THINKING', "
            "'SPEAKING', 'INTERRUPTED', 'ENDED', 'ERROR')",
            name="valid_voice_session_status",
        ),
        sa.UniqueConstraint("voice_session_id", name="uq_voice_sessions_voice_session_id"),
    )
    op.create_index("ix_voice_sessions_organisation_id", "voice_sessions", ["organisation_id"])
    op.create_index("ix_voice_sessions_conversation_id", "voice_sessions", ["conversation_id"])
    op.create_index("ix_voice_sessions_final_outcome_id", "voice_sessions", ["final_outcome_id"])
    op.create_index("ix_voice_sessions_thread_id", "voice_sessions", ["thread_id"])
    op.create_index("ix_voice_sessions_status", "voice_sessions", ["status"])


def downgrade() -> None:
    op.drop_index("ix_voice_sessions_status", table_name="voice_sessions")
    op.drop_index("ix_voice_sessions_thread_id", table_name="voice_sessions")
    op.drop_index("ix_voice_sessions_final_outcome_id", table_name="voice_sessions")
    op.drop_index("ix_voice_sessions_conversation_id", table_name="voice_sessions")
    op.drop_index("ix_voice_sessions_organisation_id", table_name="voice_sessions")
    op.drop_table("voice_sessions")
