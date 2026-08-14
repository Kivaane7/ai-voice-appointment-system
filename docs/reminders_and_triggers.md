# Reminders and Triggers

Date: 2026-08-12
Updated: 2026-08-14

This checkpoint adds a durable reminder workflow for confirmed appointments and extends it with a provider-neutral notification delivery boundary. The default remains the safe log/demo adapter, so local development and automated tests do not send real SMS, email, WhatsApp, phone calls, or browser notifications.

## Architecture

```mermaid
flowchart TD
    Booking["Successful booking confirmation"] --> ReminderService["ReminderService"]
    Cancellation["Successful cancellation"] --> ReminderService
    Reschedule["Successful reschedule"] --> ReminderService

    ReminderService --> ReminderTable["appointment_reminders table"]
    Manual["Manual trigger script"] --> ReminderService
    Scheduled["Cron-compatible scheduled script"] --> ReminderService
    ReminderService --> Revalidate["Final DB revalidation"]
    Revalidate --> Adapter["Notification delivery adapter"]
    Adapter --> Log["Log/demo"]
    Adapter --> Sms["Twilio SMS boundary"]
    Adapter --> Email["SMTP email boundary"]
    Adapter --> Sent["SENT / FAILED / SKIPPED / CANCELLED state"]
```

## Reminder model

`AppointmentReminder` stores one durable reminder workflow row per appointment reminder:

- `organisation_id`
- `appointment_id`
- `reminder_type`
- `channel`
- `provider`
- `provider_message_id`
- `scheduled_for`
- `status`
- `idempotency_key`
- `attempt_count`
- `processed_at`
- `sent_at`
- `failure_reason`
- `created_at`
- `updated_at`

Statuses:

- `PENDING`: reminder exists and can be picked up when due.
- `PROCESSING`: a trigger has locked and started processing the row.
- `SENT`: demo/log delivery succeeded.
- `FAILED`: delivery adapter raised safely; failure reason is stored.
- `SKIPPED`: reminder is not usable or appointment is no longer eligible.
- `CANCELLED`: appointment was cancelled or rescheduled before delivery.

## ReminderService

`ReminderService` is the only place that owns reminder business logic:

- create reminders for confirmed future appointments;
- calculate `scheduled_for` using configurable lead time;
- find due reminders;
- lock reminder rows for processing;
- re-read appointment truth before delivery;
- enforce idempotency through DB state and idempotency keys;
- call the delivery adapter;
- persist `SENT`, `FAILED`, `SKIPPED`, or `CANCELLED`;
- support tenant-scoped trigger execution.

Default lead time:

```text
REMINDER_LEAD_TIME_HOURS=24
```

## Delivery adapters

`ReminderDeliveryAdapter` is the reminder boundary. It delegates to provider-neutral notification adapters and persists provider metadata only after successful delivery.

Current supported boundaries:

```text
NotificationDeliveryAdapter
├── LogNotificationDeliveryAdapter
├── TwilioSmsNotificationAdapter
└── SmtpEmailNotificationAdapter
```

The log adapter records safe demo delivery metadata and does not contact external services.

The Twilio SMS and SMTP email adapters are optional and mockable. Normal startup
does not require credentials, and automated tests inject fake providers instead
of sending real customer messages.

## Booking integration

After a booking is truly confirmed and the appointment row is flushed, `BookingExecutionService` calls:

```text
ReminderService.create_for_appointment(...)
```

This happens inside the same transaction as the appointment creation.

Failed bookings, validation errors, slot conflicts, and duplicate booking retries do not create duplicate reminders.

## Cancellation integration

After a cancellation is approved and the appointment is set to `CANCELLED`, `CancellationExecutionService` calls:

```text
ReminderService.invalidate_for_appointment(...)
```

Future `PENDING` or `PROCESSING` reminders for that appointment become `CANCELLED` and cannot be sent.

## Reschedule integration

Rescheduling keeps auditability:

- source appointment becomes `RESCHEDULED`;
- source appointment reminder becomes `CANCELLED`;
- replacement appointment is created as `CONFIRMED`;
- replacement appointment gets a new reminder.

Old reminders are not repointed to new appointments.

## Trigger paths

Manual trigger:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_due_reminders
```

Cron-compatible scheduled trigger:

```powershell
.\.venv\Scripts\python.exe -m scripts.scheduled_reminder_trigger
```

Both scripts delegate to the same `ReminderService.run_due(...)` method.

No FastAPI startup loop, Windows scheduler installation, Redis, Celery, or deployment automation is added in this checkpoint.

Example deployment scheduling:

```text
*/5 * * * * cd /app && .venv/bin/python -m scripts.scheduled_reminder_trigger
```

On Windows, the same command can be configured in Task Scheduler. The
application does not invent or expose a next scheduler run time unless the
deployment scheduler provides one.

## Idempotency

Reminder creation uses a unique idempotency key:

```text
appointment:{appointment_id}:{reminder_type}:{channel}
```

Trigger idempotency is DB-backed:

- `PENDING` rows are eligible;
- `SENT`, `FAILED`, `SKIPPED`, and `CANCELLED` rows are ignored on later runs.

## Concurrency

Due reminder selection uses row locking with `FOR UPDATE SKIP LOCKED`. If two workers run at the same time, only one worker can process a reminder row.

## Final DB revalidation

Before delivery, the service re-reads the appointment with a row lock and sends only if:

- appointment exists;
- appointment belongs to the same organisation as the reminder;
- appointment status is `CONFIRMED`;
- appointment start time is still in the future.

Cancelled, rescheduled, missing, inactive, or past appointments are not delivered.

## Manual demo commands

Use the test/demo database only. Do not destructively change normal development data.

1. Create or confirm a future appointment through the existing booking flow.
2. Verify the reminder row:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_due_reminders
```

3. In a safe test/demo setup, make the reminder due by setting `scheduled_for` to a time in the past.
4. Run the manual trigger:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_due_reminders
```

5. Verify the reminder status is `SENT`.
6. Run the trigger again.
7. Verify there is no duplicate send and the status remains `SENT`.
8. Cancel a future appointment.
9. Verify the old pending reminder becomes `CANCELLED`.
10. Reschedule a future appointment.
11. Verify the source reminder is `CANCELLED` and the replacement appointment has a new `PENDING` reminder.

## Provider setup required for real delivery

Real delivery is intentionally not enabled by default.

For Twilio SMS, configure:

- `TWILIO_ACCOUNT_SID`
- `TWILIO_AUTH_TOKEN`
- `TWILIO_PHONE_NUMBER`

For SMTP email, configure:

- `NOTIFICATION_FROM_EMAIL`
- `SMTP_HOST`
- `SMTP_PORT`
- `SMTP_USERNAME` and `SMTP_PASSWORD` if the server requires authentication
- `SMTP_USE_TLS`

Do not store secrets in Git.

## Operator control UI

`/control/` now includes an Automation / Notifications section backed by real
reminder rows for the configured demo tenant. It shows:

- status counts;
- recent reminder activity;
- channel and provider;
- safe appointment reference;
- scheduled and sent time;
- attempt count;
- failure reason when present.
