# LangGraph Checkpointing — Phases 6A, 6B, and 6C

Phase 6A adds the dependency, configuration, resource, and application-lifecycle
seam. Phase 6B maps application conversations to LangGraph threads. Phase 6C
adds controlled test-only PostgreSQL setup and verifies checkpoint durability
across resource reconstruction. Full FastAPI restart recovery remains Phase 6D.

## Current behavior

- `InMemorySaver` remains the normal default checkpointer.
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
- PostgreSQL checkpoint setup is explicit and test-only during Phase 6C.
- The setup guard requires an explicit checkpoint database URL whose database
  name ends in `_test`; it never falls back to `DATABASE_URL`.
- A PostgreSQL runtime resource can be reconstructed and retrieve the same
  checkpoint thread after the first pool, saver, and graph are closed.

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

## PostgreSQL saver setup and ownership

The PostgreSQL saver uses a synchronous, dedicated Psycopg connection pool that
is separate from SQLAlchemy's engine pool. It is not selected by default.

`setup_test_checkpoint_database()` validates the explicit protected URL before
opening a pool, calls `PostgresSaver.setup()`, and closes the pool after success
or failure. Saver-owned tables are:

- `checkpoint_migrations`
- `checkpoints`
- `checkpoint_blobs`
- `checkpoint_writes`

These third-party tables are not represented by SQLAlchemy models and are not
managed by Alembic. Application migrations continue to own only application
tables.

Phase 6C deliberately does not:

- add an Alembic migration;
- change SQLAlchemy models;
- run setup during normal FastAPI startup;
- run setup against the development database; or
- claim full application restart recovery.

`CHECKPOINT_SETUP_ON_STARTUP=true` remains rejected so accidental startup DDL
cannot occur.

## Phase 6C verification

- The controlled setup created all four expected saver-owned tables in the
  protected `_test` database.
- A deterministic graph invocation wrote a checkpoint using the application
  conversation UUID as `configurable.thread_id`.
- A newly constructed pool, saver, graph, and service retrieved that checkpoint.
- A later same-thread invocation created newer checkpoint versions.
- A separate application UUID retained isolated checkpoint state.
- A valid unknown application UUID failed before graph execution and wrote no
  checkpoint row.
- Ordered model-visible history continued to come from `ai_messages`, with the
  current user message supplied exactly once.
- Closing the checkpoint pool before a later turn produced the existing safe
  failed-event path and did not store a successful assistant response.

The integration tests use deterministic local models and unique UUIDs. Cleanup
targets only checkpoint and application rows created by those UUIDs; application
tables are not dropped or truncated by the Phase 6C tests.

## Phase 6D full application restart verification

Phase 6D verifies two independent FastAPI application lifecycles rather than
reconstructing only the saver and graph. The integration test starts application
A, creates a conversation through `POST /agent/message`, continues it once, and
then exits the FastAPI lifespan. Shutdown closes pool A. Application B is a new
FastAPI object with a new runtime, pool, saver, deterministic model, compiled
graph, and service. It receives the same application thread UUID and continues
the same conversation.

The automated restart test proves:

- application, runtime, pool, saver, graph, and model objects differ across the
  two lifecycles;
- the application conversation ID, application thread UUID, and LangGraph
  `configurable.thread_id` remain the same;
- checkpoint state exists before restart and later checkpoint versions are
  written after restart;
- ordered `ai_messages` remain authoritative model-visible history and the
  current user message is supplied exactly once;
- the introduction appears only on the first successful turn;
- a separate conversation remains isolated;
- a valid unknown UUID returns `404` and creates no checkpoint; and
- both checkpoint pools close safely, including an idempotent second close.

On 4 August 2026 (Asia/Colombo), a controlled local HTTP verification also ran
two separate Uvicorn/FastAPI processes with the protected PostgreSQL checkpoint
test database and a deterministic model. Lifecycle A answered the name recall
question and shut down cleanly. Lifecycle B reused the same thread and
conversation, answered that the user needed an appointment, and shut down
cleanly. The checkpoint count advanced from 6 to 9, the six persisted message
roles remained `user, assistant, user, assistant, user, assistant`, the
introduction count remained one, and a fresh thread did not know the first
thread's name. The two verification conversations and their checkpoint rows
were removed afterward.

This result does not claim that checkpoints are the sole source of conversational
memory. Application `ai_messages` provide model-visible history; PostgreSQL
LangGraph checkpoints independently provide durable workflow state.

## Configuration

The default configuration is:

```text
CHECKPOINT_BACKEND=memory
CHECKPOINT_POOL_MIN_SIZE=1
CHECKPOINT_POOL_MAX_SIZE=5
CHECKPOINT_SETUP_ON_STARTUP=false
LANGGRAPH_STRICT_MSGPACK=true
```

`CHECKPOINT_DATABASE_URL` is protected. Normal PostgreSQL runtime construction
may use the deliberately selected runtime URL, but controlled table setup
requires an explicit `_test` checkpoint URL and never uses the development URL.
URLs and credentials must not be logged or returned by the API.

## Phase 6D completion and decisions still requiring TL approval

The controlled FastAPI stop/start proof is complete locally. PostgreSQL
checkpointing still remains opt-in, and nothing in Phase 6 automatically creates
checkpoint tables during normal startup.

- Existing database versus a separate checkpoint database
- Controlled production setup command
- Separate DDL/setup database identity
- Production pool sizing
- Checkpoint retention and deletion
- Encryption and key-management requirements

Those decisions must be approved before PostgreSQL persistence is activated.
