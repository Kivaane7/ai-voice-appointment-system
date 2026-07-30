# AI Voice Appointment System

Checkpoint 1 establishes the service foundation for the Techorin AI Voice Appointment System. It intentionally contains no database, AI model, LangGraph, appointment, voice, or scheduling implementation.

## Product direction

This is a general-purpose, domain-neutral appointment platform for service-based organisations. It is not a healthcare-clinic product. Healthcare, dental, and physiotherapy examples from the earlier personal prototype are reference examples only and do not define the company system.

The product will use generic concepts such as services, service providers, customers, availability, and appointments so it can later support different industries through configuration instead of clinic-specific code.

The implementation sequence agreed with the TL is:

1. Project foundation
2. PostgreSQL persistence with manually reviewed Alembic migrations
3. One-way, single-turn chat agent that introduces itself
4. Stateful LangGraph conversation and checkpointing
5. Human-in-the-loop approval before important actions
6. One reusable job callable manually or through a scheduled trigger
7. General appointment-domain features and tools
8. Voice and telephony after the chat workflow is stable

## Included in this checkpoint

- FastAPI application factory
- `GET /health` technical service-status endpoint
- Environment-based settings
- Console and rotating-file logging
- Automated tests
- Safe `.env.example`

The database-migrations phase additionally introduces PostgreSQL configuration, SQLAlchemy models for AI records, and a manually reviewed Alembic migration. See [`docs/database_migrations.md`](docs/database_migrations.md).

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

## Run tests

```powershell
pytest
```

## Scope boundary

The following work belongs in later checkpoints and is deliberately excluded here:

- Gemini integration
- LangGraph workflows and checkpointing
- Appointment-domain features
- Human-in-the-loop approval
- Manual or scheduled triggers
- RAG, vector databases, and pgvector
- Voice and telephony
