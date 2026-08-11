# Stateful multi-turn conversation

Phase 5 adds conversational continuity to the existing `POST /agent/message`
endpoint. It uses the application-owned `ai_conversations` and `ai_messages`
records as the history source. It does not add a LangGraph checkpointer.

## API contract

The first request omits `thread_id`:

```json
{
  "message": "My name is Kivi."
}
```

The response returns a new conversation and thread identifier. Later requests
send that thread identifier:

```json
{
  "message": "What is my name?",
  "thread_id": "5b6f4f20-ae0c-4d97-a3a3-cf45d547f3ef"
}
```

The follow-up response returns the same `conversation_id` and `thread_id`.
Thread identifiers are UUIDs; invalid UUIDs receive HTTP 422, while a valid but
unknown UUID receives HTTP 404.

## Conversation flow

For a new request, the service creates an `AIConversation`. For a follow-up, it
loads the existing conversation by its unique thread ID. It then:

1. Loads earlier user and assistant messages ordered by message ID.
2. Provides that history and the current user message to the graph.
3. Saves the new user and assistant messages under the same conversation.
4. Creates a separate `AIEvent` for the model call.
5. Returns the existing identifiers.

Separate thread IDs are queried independently and do not share history.

## Graph behavior

The graph remains one node and makes one Gemini call per request. Its input is:

- Persisted user/assistant history
- Current user message
- A flag controlling the application introduction

The provider receives native LangChain messages in this exact order:

1. One `SystemMessage` with the appointment-assistant instructions.
2. Earlier `HumanMessage` and `AIMessage` records in persisted chronological
   order.
3. One `HumanMessage` containing the current user message.

The system instruction permits answers about facts already supplied during the
appointment interaction, such as a name, requested appointment or service, and
date/time preferences. It also tells the model not to invent missing facts or
claim an appointment operation succeeded before controlled tools exist.

The introduction is added only when no earlier assistant response exists. The
graph has no checkpointer; durable graph state and workflow recovery remain a
separate later phase.

## Terminal behavior

The terminal client starts without a thread ID, stores the first ID returned by
FastAPI, and sends it with every later message in the same process. Recoverable
HTTP or connection errors do not clear the stored ID. The client rejects an
unexpected changed thread ID instead of silently switching conversations.

The terminal remains a presentation adapter. It does not call Gemini directly,
connect to PostgreSQL, or contain agent/business logic.

## Persistence and failure behavior

- A successful first turn creates one conversation, two messages, and one event.
- Each successful follow-up adds two messages and one event to that conversation.
- An unknown thread causes no database mutation.
- Provider failures retain a safe failed event and never store raw credentials
  or provider exception details.

## Scope boundary

This phase adds only conversational continuity. It does not add appointment
domain models or operations, controlled tools, a browser interface, RAG, voice,
telephony, or LangGraph checkpoint persistence.
