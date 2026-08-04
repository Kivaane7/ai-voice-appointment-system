# Single-turn Gemini agent

> This document records the completed Phase 3 behavior. Phase 5 extends it with
> application-managed conversation history; see
> [`stateful_conversation.md`](stateful_conversation.md).

This checkpoint adds one independent AI interaction. It intentionally has no
conversation memory, checkpoint, booking tool, human approval, or scheduler.

## Request flow

```text
POST /agent/message
        -> create a new conversation and thread ID
        -> save the user message and pending model event
        -> run one LangGraph introduction node
        -> call gemini-3.5-flash-lite once
        -> save the assistant response and successful event
        -> return the response and end
```

Every HTTP request starts a new thread. Reusing state belongs to the next
backend phases after TL review. A stateful conversation contract will be
introduced first, followed by durable LangGraph checkpointing.

## Private configuration

Add a newly issued, company-approved Gemini Developer API key only to the
ignored `.env` file:

```dotenv
AI_PROVIDER=gemini
GOOGLE_API_KEY=your_private_google_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Never place a real key in `.env.example`, documentation, tests, logs, terminal
screenshots, chat messages, or Git history.

## Try one request

After applying the database migration and starting the API:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/agent/message `
  -ContentType "application/json" `
  -Body '{"message":"What can you help me with?"}'
```

The reply introduces the AI appointment assistant and answers once. The model
call is logged without message content or credentials, and the interaction is
stored in `ai_conversations`, `ai_messages`, and `ai_events`.

Automated tests replace Gemini with a fake model and do not consume API quota.

## Terminal chat-style demonstration

The current checkpoint includes a thin terminal presentation layer:

```powershell
.\.venv\Scripts\python.exe scripts\chat_client.py
```

Expected shape:

```text
AI Appointment Assistant
Type "exit" to stop.
Single-turn demo: each message starts a new conversation.

You: Hello
Agent: <one independent response>

You: exit
Chat ended.
```

The client calls `POST /agent/message` through HTTP. It accepts a configurable
API base URL, handles unavailable-backend and non-success responses, and exits
cleanly. It does not call Gemini directly, connect to PostgreSQL, run LangGraph,
or contain appointment logic.

The configurable base URL is validated before the prompt starts. Only HTTP and
HTTPS URLs with a host are accepted; embedded credentials, query strings, and
fragments are rejected with a readable error.

Although the prompt is interactive, the backend remains intentionally
single-turn. The client does not reuse the returned `thread_id`; each message
creates a separate conversation. True history continuation, thread isolation,
an introduction shown only once, and checkpoint recovery belong to the next
reviewed backend phases.

## Channel rollout

The complete reliable text chatbot comes first. A free browser microphone,
speech-to-text, and text-to-speech layer is then used for voice demonstrations
and full-flow testing. Only after that browser voice path is reliable will an
approved paid telephone provider be integrated. Every channel reuses the same
backend core; no separate telephone AI agent will be created.
