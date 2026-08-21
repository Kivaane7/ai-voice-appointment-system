"""Provider-neutral adaptive turn-taking policy for realtime voice.

Silence-based endpointing needs a shorter tolerance for ordinary conversational
turns (EAGER) and a longer one while the customer is expected to dictate a
name, phone number, email, or date/time where mid-utterance pauses are normal
(PATIENT). The signal used here is the assistant's own last utterance text —
already available on the voice session state — rather than any STT-specific
hook, so this stays decoupled from whichever speech provider is active.
"""

from __future__ import annotations

import re
from enum import StrEnum


class TurnPolicy(StrEnum):
    """Endpointing posture for the next customer turn."""

    EAGER = "EAGER"
    PATIENT = "PATIENT"


# Real human evidence: "Hello ... I would like to book an appointment"
# (one sentence with a natural mid-sentence pause) was split into two
# separate committed turns, each answered separately with a confusing gap
# in between. A brief conversational pause between clauses routinely
# exceeds 500ms, so EAGER was ending the turn mid-sentence. 700ms keeps
# ordinary short-answer endpointing snappy while giving a normal breath/
# clause pause enough room to not be mistaken for the end of the turn.
EAGER_SILENCE_MS = 700
PATIENT_SILENCE_MS = 1100

_PATIENT_HINT_PATTERN = re.compile(
    r"\b("
    r"phone number|contact number|mobile number|call(?:ing)? back on|"
    r"your name|full name|spell (?:your|that|it)|"
    r"email address|email id|your email|"
    r"date and time|what date|which date|what time|which time|"
    r"appointment reference|confirmation number|reference number|booking reference"
    r")\b",
    re.IGNORECASE,
)


def resolve_turn_policy(last_assistant_text: str | None) -> TurnPolicy:
    """Infer EAGER vs PATIENT posture from the assistant's last spoken text."""

    if not last_assistant_text:
        return TurnPolicy.EAGER
    if _PATIENT_HINT_PATTERN.search(last_assistant_text):
        return TurnPolicy.PATIENT
    return TurnPolicy.EAGER


def silence_duration_ms_for_policy(policy: TurnPolicy) -> int:
    """Return the endpointing silence tolerance for a turn policy."""

    return PATIENT_SILENCE_MS if policy == TurnPolicy.PATIENT else EAGER_SILENCE_MS
