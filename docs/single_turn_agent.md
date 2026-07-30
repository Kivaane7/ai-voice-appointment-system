# Single-turn Gemini agent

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
checkpoint, where a LangGraph checkpointer will be introduced.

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
