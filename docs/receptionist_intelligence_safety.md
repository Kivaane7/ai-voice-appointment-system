# Receptionist Intelligence and Safety

This checkpoint adds the first production-shaped intelligence and operator-safety layer for the Techorin AI Appointment Assistant.

## Scope

Implemented in this phase:

- Tenant-scoped receptionist business knowledge.
- A deterministic retrieval boundary for approved organisational information.
- Durable human handoff requests.
- A first small operator/control UI at `/control/`.

Not implemented in this phase:

- Notifications.
- Calendar integrations.
- SMS, WhatsApp, or email sending.
- Outcome summaries.
- Full monitoring dashboards.
- Telephony provider setup changes.

## Knowledge architecture

The knowledge feature is deliberately scoped to approved business information only. It is stored in PostgreSQL using:

- `knowledge_documents`
- `knowledge_chunks`

Each row is scoped by `organisation_id`, so one tenant cannot retrieve another tenant's knowledge.

The current retriever is `LexicalKnowledgeRetriever`, a deterministic local retriever behind the `KnowledgeRetriever` protocol. This was chosen for the first checkpoint because it is reliable in local development, testable without external embedding calls, and does not require pgvector setup yet.

Future vector search can replace the retriever behind the same service boundary without changing the receptionist route contract.

## Authority boundary

Knowledge answers are allowed for stable informational questions such as:

- opening hours
- location
- parking
- service descriptions
- cancellation policy
- preparation guidance
- demo pricing notes

Knowledge answers are not used as the source of truth for transactional appointment state. Booking, cancellation, rescheduling, reference lookup, and availability must continue to use the controlled backend services.

If no trusted knowledge matches, the receptionist returns a controlled fallback instead of inventing an answer.

## Human handoff lifecycle

Explicit handoff requests create or reuse a durable queue item in `human_handoffs`.

Supported statuses:

- `REQUESTED`
- `ACKNOWLEDGED`
- `RESOLVED`
- `CANCELLED`

Repeated requests in the same tenant/thread reuse the open queue item. This prevents duplicate operator work while keeping the customer conversation intact.

The assistant remains truthful: it records a request for review, but does not claim that a live person has been transferred into the demo chat.

## Operator control UI

The first control page is available at:

```text
/control/
```

It provides:

- system status
- knowledge document/chunk/category counts
- a trusted knowledge answer tester
- a human handoff queue
- acknowledge and resolve actions

The UI is intentionally small. It uses live API responses and does not display fake operational metrics.

## Manual verification

Recommended manual checks:

1. Open `/demo/`.
2. Ask: `What are your opening hours?`
3. Confirm a grounded answer with a source is returned.
4. Ask to speak with a person.
5. Open `/control/`.
6. Confirm the handoff appears in the queue.
7. Click acknowledge.
8. Click resolve.
9. Confirm the status updates without affecting the existing demo chat.

## Known limitations

- Knowledge ingestion is seeded from approved demo data only.
- Retrieval is lexical, not embedding/vector search yet.
- The control UI is an operator aid, not a full admin portal.
- Handoff records do not send external notifications yet.
