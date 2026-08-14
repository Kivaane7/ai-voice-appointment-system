"""Manual/cron-compatible trigger for pending calendar synchronization."""

from __future__ import annotations

from app.db.session import get_session_factory
from app.services.calendar_sync import CalendarSyncService


def run() -> None:
    service = CalendarSyncService()
    with get_session_factory()() as session:
        summary = service.run_pending(session)
        session.commit()
    print(f"Due: {summary['due']}")
    print(f"Processed: {summary['processed']}")
    print(f"Synced: {summary['synced']}")
    print(f"Failed: {summary['failed']}")
    print(f"Skipped: {summary['skipped']}")


if __name__ == "__main__":
    run()
