# Read-Only Appointment Receptionist Demo

This local checkpoint turns the existing stateful text agent into a
general-purpose appointment receptionist that can answer three kinds of
questions from verified business data:

- which active services are offered;
- which active staff provide a selected service; and
- which future appointment slots are currently available.

The receptionist remains deliberately read-only. It cannot create, cancel, or
reschedule an appointment and must never imply that one of those actions has
succeeded.

## Architecture

```text
Terminal chat client
        |
        v
POST /agent/message
        |
        v
Stateful LangGraph conversation
        |
        +--> canonical receptionist prompt
        |
        +--> approved read-only tools
                  |
                  +--> tenant-scoped catalog service
                              |
                              +--> PostgreSQL
```

The model never chooses an organisation ID. The application supplies the demo
organisation slug from server settings, and every catalog query resolves and
uses that tenant context. Tool responses are bounded and omit database IDs,
credentials, SQL, stack traces, and other internal details.

The one authoritative system prompt is
`app/agent/prompts/receptionist.py`. It defines the receptionist's role,
capability boundary, privacy rules, tool policy, and example scenarios. Do not
duplicate the prompt in a route, service, or client.

## Prepare the local demo

Use the existing ignored `.env` and configured development PostgreSQL database.
Never put real passwords or API keys into tracked files.

```powershell
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\python.exe scripts\seed_demo_appointment_data.py
```

The seed uses fictional records and can be run repeatedly. A later run creates
no duplicates and moves the demonstration appointment data to the next weekday
when necessary.

Start FastAPI:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

In another terminal, start the existing stateful text client:

```powershell
.\.venv\Scripts\python.exe scripts\chat_client.py
```

## Suggested TL demonstration

Ask these questions in one terminal conversation:

1. `What services do you offer?`
2. `Who provides the initial consultation?`
3. `What initial consultation times are available on YYYY-MM-DD?`
4. `Can you book the 3 PM slot for me?`

Replace `YYYY-MM-DD` with the next weekday. The first three answers must come
from the seeded catalog. The fourth answer must clearly say that booking
execution is not enabled; it must not claim a reservation was made.

Also verify isolation and error handling:

- restart the terminal client and confirm that it receives a new thread;
- ask for a nonexistent service and confirm that no service or staff member is
  invented;
- ask an unrelated question and confirm that the assistant redirects to
  appointment assistance; and
- stop PostgreSQL temporarily only if safe to do so, then confirm that the
  assistant reports an unavailable lookup without exposing an internal error.

## Read-only verification endpoints

Swagger is available at `http://127.0.0.1:8000/docs`. The following GET routes
are provided for deterministic verification:

```text
GET /catalog/services
GET /catalog/staff?service=Initial%20Consultation
GET /catalog/availability?service=Initial%20Consultation&date=YYYY-MM-DD
```

These routes return customer-safe names, descriptions, durations, prices, and
slots. They do not return internal IDs. There are no catalog POST, PUT, PATCH,
or DELETE routes in this checkpoint.

## Automated verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe -m pip check
git diff --check
```

The PostgreSQL integration tests require `TEST_DATABASE_URL` to name a database
ending in `_test`. They upgrade that protected test database to the current
Alembic head, verify the idempotent seed and filtering rules, and remove only
the fictional test organisation they create.

## Explicit exclusions

This checkpoint does not add appointment writes, human approval, RAG, browser
UI, browser voice, telephony, payment processing, notifications, or deployment.
Those remain later milestones. The same agent and domain services are intended
to be reused by future browser and voice channels after the text workflow is
reliable.
