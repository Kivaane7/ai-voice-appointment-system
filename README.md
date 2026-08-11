# AI Voice Appointment System

This branch contains the reviewed Techorin foundation, stateful multi-turn
conversation, durable LangGraph checkpoint verification, and a local
read-only appointment-receptionist demo. The receptionist can safely discover
services, staff, and future availability from PostgreSQL; appointment-changing
actions are not enabled yet.

## Product direction

This is a general-purpose, domain-neutral appointment platform for service-based organisations. It is not a healthcare-clinic product. Healthcare, dental, and physiotherapy examples from the earlier personal prototype are reference examples only and do not define the company system.

The product will use generic concepts such as services, service providers, customers, availability, and appointments so it can later support different industries through configuration instead of clinic-specific code.

The confirmed implementation and channel sequence is:

1. Project foundation
2. PostgreSQL persistence with manually reviewed Alembic migrations
3. One-way, single-turn chat agent that introduces itself
4. Chat-style terminal demonstration, followed by TL pull-request review
5. Stateful multi-turn conversation
6. LangGraph checkpointing
7. Human-in-the-loop approval before important actions
8. Manual and scheduled triggers that reuse one job service
9. General appointment-domain backend
10. Controlled appointment tools
11. Complete reliable text chatbot
12. Browser text interface
13. Free browser voice/web-call demonstration
14. Voice-flow testing and correction
15. Approved paid telephone-provider integration
16. Incoming and outgoing real calls
17. Final deployment and monitoring

Voice begins only after the text chatbot works correctly. Paid telephony begins
only after the free browser voice flow has been tested successfully. Terminal
text, browser text, browser voice, and telephone adapters will reuse the same
backend agent, services, controlled tools, PostgreSQL data, logging, and audit
infrastructure.

## Included in this checkpoint

- FastAPI application factory
- `GET /health` technical service-status endpoint
- Environment-based settings
- Console and rotating-file logging
- Automated tests
- Safe `.env.example`

The database-migrations phase additionally introduces PostgreSQL configuration, SQLAlchemy models for AI records, and a manually reviewed Alembic migration. See [`docs/database_migrations.md`](docs/database_migrations.md).

The single-turn phase added Gemini 3.5 Flash-Lite configuration, one compiled LangGraph node, `POST /agent/message`, safe model-call logging, and AI interaction records. See [`docs/single_turn_agent.md`](docs/single_turn_agent.md).

The terminal demonstration adds a thin interactive HTTP client at
`scripts/chat_client.py`. Phase 5 stores the first returned `thread_id` in the
running terminal process and sends it with later messages. The API loads the
conversation's earlier user and assistant messages, reuses the same database
conversation, and adds the introduction only to the first successful response.
See [`docs/stateful_conversation.md`](docs/stateful_conversation.md).

Phase 6A adds the checkpoint dependency and application-lifecycle seam. The
Gemini model, temporary in-memory checkpointer, compiled graph, and shared agent
service are now application-lifetime resources. Phase 6B maps each application
conversation UUID to the matching LangGraph thread. Phase 6C adds a controlled
test-only setup path for saver-owned PostgreSQL tables and verifies checkpoint
durability across pool, saver, and graph reconstruction. Phase 6D verifies the
same conversation and durable checkpoint thread across two complete FastAPI
application lifecycles, including clean pool shutdown and isolated fresh
threads. Normal startup still defaults to in-memory checkpoints. See
[`docs/langgraph_checkpointing.md`](docs/langgraph_checkpointing.md).

The read-only receptionist checkpoint adds one canonical system prompt,
tenant-scoped service/staff/availability lookups, a bounded LangGraph tool loop,
fictional idempotent demo data, and customer-safe verification endpoints. See
[`docs/receptionist_readonly_demo.md`](docs/receptionist_readonly_demo.md).

The free browser voice demonstration adds a plain HTML, CSS, and JavaScript interface
mounted at `/demo/`. It uses native browser Web Speech API for speech recognition and
synthesis, reuses the existing stateful `POST /agent/message` endpoint, and provides
full text-input fallback. See [`docs/browser_voice_demo.md`](docs/browser_voice_demo.md).

## Requirements

- Python 3.12

## Local setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

The real `.env` is ignored by Git. Keep API keys, passwords, and other secrets out of the repository.

## Run the API

```powershell
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/health`. The expected response is:

```json
{
  "status": "ok",
  "service": "AI Voice Appointment System",
  "environment": "development"
}
```

Application logs are written to the console and to `logs/app.log` by default. The `logs` directory is excluded from Git.

## Run the terminal demonstration

For the data-backed receptionist demo, first apply the reviewed migrations and
seed the fictional catalog:

```powershell
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\python.exe scripts\seed_demo_appointment_data.py
```

Start the API in one terminal, then open another terminal in the project folder:

```powershell
.\.venv\Scripts\python.exe scripts\chat_client.py
```

The client keeps one conversation active until you type `exit`. Restart the
client to begin another conversation. Configure a different backend when needed:

```powershell
$env:APPOINTMENT_API_BASE_URL = "http://127.0.0.1:8000"
.\.venv\Scripts\python.exe scripts\chat_client.py
```

or:

```powershell
.\.venv\Scripts\python.exe scripts\chat_client.py --api-base-url http://127.0.0.1:8000
```

The client calls FastAPI only. It does not call Gemini, open a PostgreSQL
connection, run LangGraph, or contain appointment business rules.
The configured API base URL must use `http://` or `https://`, include a host,
and must not contain embedded credentials, a query string, or a fragment.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

PostgreSQL integration tests require the ignored local `TEST_DATABASE_URL` to
target a database whose name ends in `_test`. Phase 6C explicitly reuses that
protected test setting for checkpoint verification; it never falls back to the
development database for saver setup. Phase 6D uses deterministic models for
restart assertions and creates separate FastAPI application objects and
checkpoint resources for the before- and after-restart lifecycles.

## Run the browser voice demonstration

Start the API in PowerShell:

```powershell
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/demo/` in a modern browser (Google Chrome, Microsoft Edge, or Apple Safari).
Click **Start Speaking** to begin voice recognition or type directly into the text input.

## Controlled appointment lifecycle

The application now supports deterministic booking, cancellation, and
same-service rescheduling through application-owned PostgreSQL services.
Cancellation and rescheduling verify the appointment reference, normalized
customer phone, and server-controlled organisation before revealing details.
Every write requires an operation-specific LangGraph confirmation interrupt.
Rescheduling preserves the original row as `RESCHEDULED`, creates one new
`CONFIRMED` replacement, and records durable source-to-replacement lineage in
`appointment_operations`. The language model has no unrestricted database-write
tool.

## Scope boundary

The following work belongs in later checkpoints and is deliberately excluded here:

- Service-changing reschedules
- Manual or scheduled triggers
- RAG, vector databases, and pgvector
- Notifications and reminders
- Paid telephony and real incoming/outgoing calls
