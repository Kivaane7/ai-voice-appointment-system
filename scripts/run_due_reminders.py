"""Manual trigger for due appointment reminders."""

from __future__ import annotations

from app.db.session import get_session_factory
from app.services.reminders import ReminderService


def run() -> None:
    service = ReminderService()
    with get_session_factory()() as session:
        due = service.due_count(session)
        summary = service.run_due(session)
        session.commit()
    print(f"Due: {due}")
    print(f"Processed: {summary.processed}")
    print(f"Skipped: {summary.skipped}")
    print(f"Failed: {summary.failed}")


if __name__ == "__main__":
    run()
