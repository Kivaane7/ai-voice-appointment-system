# LangGraph Checkpointing — Phases 6A and 6B

Phase 6A adds the dependency, configuration, resource, and application-lifecycle
seam needed for later durable LangGraph checkpointing. It does not activate
PostgreSQL checkpoint persistence.

## Current behavior

- `InMemorySaver` is the temporary default checkpointer.
- FastAPI creates the checkpoint resource, Gemini model, compiled graph, and
  conversation service once during application startup.
- The shared service does not retain a request-scoped SQLAlchemy session. Each
  request supplies its own session to the shared service.
- FastAPI closes the checkpoint resource once during shutdown.
- Partial runtime startup failures close resources that were already opened.
- Phase 6B maps the resolved application conversation UUID directly to
  LangGraph's `configurable.thread_id`.
- All turns in one application conversation therefore share one in-memory
  LangGraph checkpoint thread. Separate application conversations remain
  isolated.

## Memory authority

The existing `ai_messages` records remain authoritative for model-visible
conversation history. Each request still loads ordered user and assistant
messages from the application database and supplies the current user message
exactly once. LangGraph checkpoint state does not replace or accumulate a
second conversation transcript in this checkpoint.

The service resolves or creates the application conversation before invoking
the graph. A valid but unknown UUID therefore fails before LangGraph executes
and cannot create checkpoint state. Each invocation supplies a complete
replacement value for `history`, `user_message`, and `include_introduction`.

The three storage responsibilities remain separate:

1. `ai_conversations`, `ai_messages`, and `ai_events` store application history
   and audit information.
2. LangGraph checkpointers store workflow execution state.
3. Operational logs store startup, shutdown, request, and troubleshooting data.

Logs are not conversation memory.

## PostgreSQL saver preparation

The PostgreSQL saver dependency and a synchronous, dedicated Psycopg connection
pool factory are present for later work. The pool is separate from SQLAlchemy's
engine pool. It is not selected by default.

Phase 6A deliberately does not:

- call `PostgresSaver.setup()`;
- create checkpoint tables;
- add an Alembic migration;
- change SQLAlchemy models;
- prove state restoration after a restart; or
- claim durable checkpoint persistence.

`CHECKPOINT_SETUP_ON_STARTUP=true` is rejected for the PostgreSQL backend during
Phase 6A so accidental development-database DDL cannot occur.

## Configuration

The default configuration is:

```text
CHECKPOINT_BACKEND=memory
CHECKPOINT_POOL_MIN_SIZE=1
CHECKPOINT_POOL_MAX_SIZE=5
CHECKPOINT_SETUP_ON_STARTUP=false
LANGGRAPH_STRICT_MSGPACK=true
```

`CHECKPOINT_DATABASE_URL` is protected and can fall back internally to
`DATABASE_URL` only when the PostgreSQL backend is deliberately selected. URLs
and credentials must not be logged or returned by the API.

## Decisions still requiring TL approval

- Existing database versus a separate checkpoint database
- Controlled production setup command
- Separate DDL/setup database identity
- Production pool sizing
- Checkpoint retention and deletion
- Encryption and key-management requirements

Those decisions must be approved before PostgreSQL persistence is activated.
