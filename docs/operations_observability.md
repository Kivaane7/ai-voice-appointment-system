# Receptionist Operations Observability & Conversation Outcomes

This document describes the application-level operational observability and outcome tracking architecture for the Techorin AI Receptionist.

---

## 1. Purpose

Production voice-agent and receptionist products require staff and operators to understand:
- What customers asked
- What the AI did
- Whether the interaction succeeded
- Whether an appointment was created, modified, or cancelled
- Whether a human operator handoff was requested
- Which channel was used
- Which external integration issues occurred

This is application-level operational observability. It is **not** an infrastructure monitoring or APM replacement.

---

## 2. Architecture & Source of Truth

### Authoritative Domain State
- Business outcomes are derived **strictly from PostgreSQL domain transaction results**, not from assistant prose or speculative model inference.
- `BookingExecutionService` commit $\rightarrow$ `BOOKED`
- `CancellationExecutionService` commit $\rightarrow$ `CANCELLED`
- `RescheduleExecutionService` commit $\rightarrow$ `RESCHEDULED`
- `HumanHandoffService.request_handoff` $\rightarrow$ `HANDOFF_REQUESTED`
- Observability recording failures **never invalidate** a successful customer business action.

### Durable Interaction Outcomes (`conversation_outcomes`)
The `conversation_outcomes` table stores normalized, small summary records:
- `organisation_id`: Strict tenant scoping.
- `conversation_id` / `thread_id`: Linked to durable conversation history.
- `channel`: `CHAT`, `BROWSER_VOICE`, `WEBRTC`, `PHONE`, `SMS`, `WHATSAPP`.
- `outcome_type`: `BOOKED`, `VIEWED_APPOINTMENT`, `CANCELLED`, `RESCHEDULED`, `INFORMATION_PROVIDED`, `HANDOFF_REQUESTED`, `ABANDONED`, `FAILED`, `NO_ACTION`.
- `status`: `SUCCESS`, `FAILED`, `ABANDONED`, `IN_PROGRESS`.
- `summary`: Safe deterministic summary string.
- `appointment_id`, `handoff_id`: Optional entity linkages.
- `idempotency_key`: Deduplicates retry attempts.

---

## 3. Transcript Safety & PII Masking

1. **User/Assistant Visible Messages Only**: Operator transcript views present only model/user visible turns from `AIMessage` (`role` $\in \{"user", "assistant"\}$).
2. **Exclusion of Hidden Data**: Chain-of-thought, system prompts, tool execution payloads, and secret tokens are strictly excluded from transcript APIs.
3. **PII Masking**: Customer phone numbers are masked in operator API responses and UI presentation (e.g. `******0003` or `+94*****0003`) without altering authoritative database records.

---

## 4. Deterministic Summaries

Summaries are generated via deterministic templates rather than extra LLM calls:
- *"Booked appointment APT-12345."*
- *"Cancelled appointment APT-12345."*
- *"Rescheduled appointment to APT-67890."*
- *"Customer requested human assistance."*

---

## 5. Integration Health vs Interaction Failures

External integration failures (such as a Google Calendar outbox sync retry or SMS delivery failure) are captured in `CalendarSync` and `AppointmentReminder` status tables and surfaced under **System Health / Recent Issues**. They do **not** mark a successful booking interaction as failed.

---

## 6. Control APIs & UI Surface

- `GET /control/api/operations/summary`: Overall session and domain counters.
- `GET /control/api/conversations/recent`: Recent customer conversations with outcome badge, channel, masked customer reference, and message counts.
- `GET /control/api/conversations/{thread_id}`: Chronological customer/receptionist message history and outcome timeline.
- `GET /control/api/operations/failures`: Recent issues across calendar syncs, reminders, and conversation failures.
- `GET /control/api/operations/integrations`: Live status of AI provider, Calendar Sync, Reminder Automation, and Handoff Queue.
