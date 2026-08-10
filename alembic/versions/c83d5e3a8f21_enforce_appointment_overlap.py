"""Enforce active appointment overlap integrity.

Revision ID: c83d5e3a8f21
Revises: 8289af63910c
Create Date: 2026-08-10
"""

from collections.abc import Sequence

from alembic import op


revision: str = "c83d5e3a8f21"
down_revision: str | None = "8289af63910c"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add the PostgreSQL resources that prevent active staff overlap."""

    op.execute("CREATE EXTENSION IF NOT EXISTS btree_gist")
    op.execute(
        """
        ALTER TABLE appointments
        ADD CONSTRAINT excl_appointments_staff_active_overlap
        EXCLUDE USING gist (
            staff_id WITH =,
            tstzrange(start_time, end_time, '[)') WITH &&
        )
        WHERE (status IN ('PENDING', 'CONFIRMED'))
        """
    )


def downgrade() -> None:
    """Remove only the appointment overlap constraint owned here."""

    op.execute(
        """
        ALTER TABLE appointments
        DROP CONSTRAINT excl_appointments_staff_active_overlap
        """
    )
