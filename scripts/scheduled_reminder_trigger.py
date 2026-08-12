"""Cron-compatible scheduled trigger for due appointment reminders."""

from __future__ import annotations

from scripts.run_due_reminders import run


if __name__ == "__main__":
    run()
