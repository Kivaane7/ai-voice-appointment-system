# Calendar Synchronization

Date: 2026-08-14

This checkpoint adds a production-style calendar synchronization boundary for appointments. PostgreSQL remains the only authoritative appointment source. Google Calendar is a sync target only.

## Architecture

```mermaid
flowchart TD
    Booking["Confirmed booking"] --> Outbox["calendar_syncs outbox"]
    Cancellation["Cancelled appointment"] --> Outbox
    Reschedule["Reschedule: old RESCHEDULED, new CONFIRMED"] --> Outbox
    Outbox --> Job["python -m scripts.run_calendar_sync"]
    Job --> Service["CalendarSyncService"]
    Service --> Adapter["CalendarAdapter"]
    Adapter --> Demo["LogCalendarAdapter"]
    Adapter --> Google["GoogleCalendarAdapter"]
```

Business services do not call Google directly. They only create durable sync requests inside the appointment transaction.

## Source of truth

The appointment record in PostgreSQL is authoritative.

If a booking succeeds but Google Calendar fails:

- appointment remains `CONFIRMED`;
- calendar sync becomes `FAILED`;
- retry can be run later.

If cancellation/reschedule succeeds but Google Calendar fails:

- appointment state remains correct in PostgreSQL;
- calendar sync records show the provider failure.

## Calendar sync model

`CalendarSync` stores one tenant-scoped outbox row:

- `organisation_id`
- `appointment_id`
- `provider`
- `operation`
- `status`
- `external_event_id`
- `idempotency_key`
- `attempt_count`
- `last_error`
- `requested_at`
- `processed_at`
- `synced_at`

Operations:

- `CREATE`
- `UPDATE`
- `CANCEL`

Statuses:

- `PENDING`
- `PROCESSING`
- `SYNCED`
- `FAILED`
- `SKIPPED`
- `CANCELLED`

## Google Calendar provider

`GoogleCalendarAdapter` uses the Google Calendar Events API:

- create: `events.insert`
- cancel: `events.delete`

Events use deterministic provider event IDs generated from the appointment ID and reference. This makes retries safer because the same appointment maps to the same event identity.

Timed events include:

- `start.dateTime`
- `end.dateTime`
- `timeZone`

Event content intentionally avoids unnecessary customer PII. It includes appointment reference, service, staff, location, and a note that PostgreSQL is authoritative.

## Reschedule strategy

Reschedule uses:

```text
cancel old event + create new event
```

This matches the current appointment model, where the old appointment becomes `RESCHEDULED` and the replacement appointment is a new `CONFIRMED` record. It is simpler to audit and avoids mutating an old event into a different appointment identity.

## Processing

Manual or cron-compatible trigger:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_calendar_sync
```

Example deployment scheduler:

```text
*/5 * * * * cd /app && .venv/bin/python -m scripts.run_calendar_sync
```

No infinite FastAPI loop, Celery, Redis, or Windows Scheduled Task creation is added.

## Configuration

Normal startup works without Google Calendar configured.

Optional production configuration:

- `GOOGLE_CALENDAR_ENABLED=true`
- `GOOGLE_CALENDAR_ID=primary`
- `GOOGLE_CALENDAR_CREDENTIALS_FILE=/secure/path/service-account.json`
- `GOOGLE_CALENDAR_SCOPES=https://www.googleapis.com/auth/calendar.events`

Do not store credentials in Git.

## Operator control

`/control/` includes a Calendar Sync section backed by real database rows. It shows:

- pending/synced/failed counts;
- provider configured status;
- trigger command;
- recent sync activity;
- operation, status, attempts, safe error, and external event ID.

If credentials are absent, provider status is:

```text
MANUAL SETUP REQUIRED
```

This does not block local booking, cancellation, rescheduling, reminders, voice, or chat.
