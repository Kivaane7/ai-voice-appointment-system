# Techorin Appointment Agent — Model Reply Evaluation

Date: 2026-08-13
Purpose: compare receptionist reply capability for TL review without permanently
changing the production model.

## Model Profiles

The application now uses one configurable selector:

```text
AI_MODEL_PROFILE=model_1
```

That selector resolves through `app/agent/model_registry.py` before the existing
Gemini model factory is created.

| Profile | Provider | Model ID | Label |
|---|---|---|---|
| `model_1` | Gemini | `gemini-3.5-flash-lite` | Fast / current default |
| `model_2` | Gemini | `gemini-3.5-flash` | Stronger comparison |
| `model_3` | Gemini | `gemini-3.6-flash` | Latest balanced comparison |

All profiles reuse the same existing `GOOGLE_API_KEY` configuration. API keys
are not stored in the registry.

## Default

The normal default remains:

```text
AI_MODEL_PROFILE=model_1
```

which resolves to:

```text
gemini-3.5-flash-lite
```

## Evaluation Harness

Run one model profile at a time:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_model_replies --model model_1
.\.venv\Scripts\python.exe -m scripts.evaluate_model_replies --model model_2
.\.venv\Scripts\python.exe -m scripts.evaluate_model_replies --model model_3
```

The script uses the same central model registry and the canonical receptionist
system prompt. It uses only six fixed prompts per model to preserve free quota.

## Fixed Scenarios

1. Greeting / naturalness
2. Service discovery
3. Natural booking
4. Interruption during active booking
5. Ambiguous request
6. Correction / context

## Scoring Dimensions

Score each model from 1 to 5:

1. Naturalness
2. Context understanding
3. Conciseness
4. Clarification quality
5. Correction handling
6. Business-rule compliance
7. Hallucination resistance
8. Conversation continuity

Correctness and business truth outrank style. A model that sounds better but
invents appointment truth should not be preferred.

## Results

| Dimension | model_1 | model_2 | model_3 |
|-----------|---------|---------|---------|
| Naturalness | 4/5 — friendly and usable | 2/5 — first reply good, later empty | 2/5 — first reply good, then unstable |
| Context | 3/5 — understood booking/correction but weak interruption handling | 1/5 — empty replies prevent evaluation | 1/5 — disconnected before full evaluation |
| Conciseness | 4/5 — generally short | 2/5 — empty replies are not usable | 2/5 — first reply concise, later unusable |
| Clarification | 4/5 — asked for missing service/time | 1/5 — empty replies | 1/5 — incomplete run |
| Corrections | 4/5 — handled Friday correction naturally | 1/5 — empty reply | Not fully measured |
| Business truth | 3/5 — did not invent services, but Scenario 4 misread Vijay as possible staff/service lookup | Not usable | Not usable |
| Hallucination resistance | 3/5 — no fake slots, but weak out-of-scope boundary in one prompt | Not usable | Not usable |
| Continuity | 3/5 — handled correction prompt, weak interruption prompt | Not usable | Not usable |
| Approx latency | ~0.92s–1.23s per successful call | ~1.64s–5.06s per call | 2.81s, 15.67s, then 75.59s disconnect |
| API calls used | 6 | 6 | 2 successful calls, then stopped on provider disconnect |
| Access / quota notes | Accessible after network permission; no quota issue observed | Accessible, but produced empty content for scenarios 2–6 | Accessible briefly, then provider disconnected without response |

## Scenario Notes

### model_1 — `gemini-3.5-flash-lite`

- Completed all six fixed scenarios.
- Fastest and most stable during this run.
- Good enough natural receptionist phrasing.
- Main weakness: in the interruption scenario, it tried to treat “Who is Vijay?”
  as a possible staff/service lookup instead of a clean out-of-scope interruption.
- It did not invent concrete appointment slots or booking success.

### model_2 — `gemini-3.5-flash`

- Completed six API calls.
- First greeting was natural.
- Scenarios 2–6 returned empty content through the current LangChain/Gemini
  boundary, so it is not reliable for the demo without further provider-response
  investigation.

### model_3 — `gemini-3.6-flash`

- First greeting was natural.
- Service-discovery call returned empty content after high latency.
- Third call disconnected after 75.59 seconds with:

```text
RemoteProtocolError: Server disconnected without sending a response.
```

- Stopped immediately to avoid repeated quota/access retries.

## TL Recommendation

For the current TL demo, keep `model_1` / `gemini-3.5-flash-lite` as the active
default. It was the only profile that completed all six fixed scenarios and it
was clearly the fastest.

Do not switch permanently to `model_2` or `model_3` based on this run. Although
their first greetings sounded natural, both were unreliable through the current
application/provider boundary: `model_2` produced empty replies for most
scenarios, and `model_3` became slow and disconnected.

Recommended TL message:

> We added a configurable model registry and ran a small controlled comparison.
> The current default model remains the safest for demo because it completed the
> test set fastest. Stronger/later profiles are now easy to switch to for future
> testing, but they were not stable enough in this run to replace the current
> default.

## Architecture Check

```text
AI_MODEL_PROFILE
        ↓
Model Registry
        ↓
Model Factory
        ↓
ConversationAgentService
        ↓
Same LangGraph graph and business services
```

No separate appointment agent or duplicate business logic was introduced.
