# AI Voice Appointment System

The current review set establishes the first three checkpoints of the Techorin AI Voice Appointment System: the service foundation, PostgreSQL persistence, and one independent single-turn AI interaction.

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

The single-turn phase adds Gemini 3.5 Flash-Lite configuration, one compiled LangGraph introduction node, `POST /agent/message`, safe model-call logging, and AI interaction records. It creates a new thread for every request and has no conversation memory. See [`docs/single_turn_agent.md`](docs/single_turn_agent.md).

The terminal demonstration adds a thin interactive HTTP client at
`scripts/chat_client.py`. It makes the existing checkpoint easier to show, but
it does not add memory: every entered message still starts a new conversation.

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

Start the API in one terminal, then open another terminal in the project folder:

```powershell
.\.venv\Scripts\python.exe scripts\chat_client.py
```

The client displays the current limitation explicitly and stops when you type
`exit`. Configure a different backend when needed:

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
pytest
```

## Scope boundary

The following work belongs in later checkpoints and is deliberately excluded here:

- LangGraph checkpoint persistence and multi-turn memory
- Appointment-domain features
- Human-in-the-loop approval
- Manual or scheduled triggers
- RAG, vector databases, and pgvector
- Browser text and browser voice interfaces
- Paid telephony and real incoming/outgoing calls
