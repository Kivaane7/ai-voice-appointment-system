"""Regression coverage: Voice, typed Chat, and speech-from-Chat are different
input/output surfaces over the SAME conversation - never separate conversations.

Both the WebRTC/WebSocket voice path (VoiceSessionService.accept_final_transcript,
app/voice/session.py) and the typed Chat HTTP path (POST /agent/message,
app/api/routes/agent.py) call the exact same
`ConversationAgentService.respond(message, session=..., thread_id=...)` boundary -
that single call site is what guarantees continuity in production. These tests
stay at that same boundary (the pattern already used by
tests/test_realtime_voice.py's RecordingAgentService) rather than re-implementing
conversation/thread resolution: a stateful fake agent stands in for
ConversationAgentService so the test can assert exactly what was called, how many
times, and with which thread_id, without requiring a live LLM or Postgres
(those are covered separately by tests/test_booking_conversation.py and
tests/test_conversation_lifecycle.py).
"""

from dataclasses import dataclass, field
from types import SimpleNamespace

from app.voice.session import VoiceSessionService


@dataclass
class StatefulBookingAgentService:
    """Deterministic multi-turn booking workflow keyed by thread_id.

    Mirrors the real ConversationAgentService.respond() contract (same
    return shape, same thread_id-keyed conversation resolution) so it is a
    faithful stand-in for proving transport-layer continuity, without
    depending on a real LLM or database.
    """

    def __post_init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self._conversations: dict[str, dict[str, object]] = {}
        self._next_conversation_id = 1

    def respond(self, message: str, *, session: object, thread_id: str | None = None):
        if thread_id is None:
            thread_id = f"generated-thread-{self._next_conversation_id}"
        record = self._conversations.get(thread_id)
        if record is None:
            record = {
                "conversation_id": self._next_conversation_id,
                "history": [],
                "state": {},
            }
            self._next_conversation_id += 1
            self._conversations[thread_id] = record
        record["history"].append(message)
        self.calls.append({"message": message, "thread_id": thread_id, "session": session})
        response = self._advance(record["state"], message)
        return SimpleNamespace(
            conversation_id=record["conversation_id"],
            thread_id=thread_id,
            response=response,
            provider="test",
            model="deterministic",
        )

    def _advance(self, state: dict[str, object], message: str) -> str:
        lowered = message.casefold()
        if "service" not in state:
            if "initial consultation" in lowered:
                state["service"] = "Initial Consultation"
                return "Great, an Initial Consultation. What date would you prefer?"
            return "What service would you like to book?"
        if "date" not in state:
            state["date"] = message.rstrip(".")
            return "Morning or afternoon?"
        if "period" not in state:
            state["period"] = message.rstrip(".")
            return (
                f"Checking {state['date']} {state['period']} availability. "
                "1) 9:00am 2) 2:00pm. Which slot would you like?"
            )
        if "slot" not in state:
            state["slot"] = message.rstrip(".")
            return (
                f"Booked your {state['service']} on {state['date']} "
                f"({state['period']}), {state['slot']}. See you then!"
            )
        return "Is there anything else I can help with?"

    def history_for(self, thread_id: str) -> list[str]:
        return list(self._conversations[thread_id]["history"])

    def state_for(self, thread_id: str) -> dict[str, object]:
        return dict(self._conversations[thread_id]["state"])

    def conversation_id_for(self, thread_id: str) -> int:
        return self._conversations[thread_id]["conversation_id"]


def _commit_voice_transcript(service: VoiceSessionService, voice_session_id: str, text: str) -> SimpleNamespace:
    """Drive one committed voice turn exactly as session.py does on SPEECH_STOPPED."""

    service.stop_listening(voice_session_id)
    events = service.accept_final_transcript(voice_session_id, text, session=object())
    final_event = next(event for event in events if event.type.value == "transcript.final")
    done_event = next(event for event in events if event.type.value == "response.text.done")
    return SimpleNamespace(final=final_event, done=done_event, events=events)


def test_voice_chat_voice_round_trip_preserves_one_conversation() -> None:
    """The full acceptance sequence: Chat starts a booking, a voice session
    continues it, Chat continues it again, and a second (new) voice session
    finishes it - all as one conversation/thread throughout."""

    agent = StatefulBookingAgentService()

    # 1-3. First turn enters through the normal Chat/agent path.
    chat_result = agent.respond(
        "I want to book an Initial Consultation.", session=object(), thread_id=None
    )
    conversation_id = chat_result.conversation_id
    thread_id = chat_result.thread_id
    assert "date" in chat_result.response.lower()
    assert len(agent.calls) == 1

    # 4. Attach a voice session to that same thread.
    voice_service = VoiceSessionService(agent)
    voice_state = voice_service.create_session(thread_id=thread_id)
    assert voice_state.thread_id == thread_id

    # 5-6. Submit the next committed voice transcript and verify continuity.
    turn = _commit_voice_transcript(voice_service, voice_state.voice_session_id, "Next Monday.")
    assert turn.final.thread_id == thread_id
    assert turn.done.thread_id == thread_id
    assert voice_state.thread_id == thread_id
    assert agent.conversation_id_for(thread_id) == conversation_id
    assert len(agent.calls) == 2
    assert agent.calls[1]["thread_id"] == thread_id
    # Continues the existing workflow - asks for morning/afternoon, does not
    # greet or restart by asking for the service again.
    assert "morning" in turn.done.payload["text"].lower()
    assert "which service" not in turn.done.payload["text"].lower()
    assert "hello" not in turn.done.payload["text"].lower()
    # No duplicate user turn: exactly the two messages sent so far, in order.
    assert agent.history_for(thread_id) == [
        "I want to book an Initial Consultation.",
        "Next Monday.",
    ]

    # 7. End that voice session - must not touch conversation state.
    voice_service.close_session(voice_state.voice_session_id)
    assert agent.conversation_id_for(thread_id) == conversation_id
    assert agent.history_for(thread_id) == [
        "I want to book an Initial Consultation.",
        "Next Monday.",
    ]

    # 8-9. Submit a normal Chat turn on the same thread; context continues.
    chat_result_2 = agent.respond("Afternoon.", session=object(), thread_id=thread_id)
    assert chat_result_2.thread_id == thread_id
    assert chat_result_2.conversation_id == conversation_id
    assert "which slot" in chat_result_2.response.lower()
    assert len(agent.calls) == 3
    assert agent.history_for(thread_id) == [
        "I want to book an Initial Consultation.",
        "Next Monday.",
        "Afternoon.",
    ]

    # 10. Start a NEW voice session attached to the same conversation/thread.
    voice_state_2 = voice_service.create_session(thread_id=thread_id)
    assert voice_state_2.voice_session_id != voice_state.voice_session_id

    # 11-12. Submit the final slot selection and verify preserved context.
    turn_2 = _commit_voice_transcript(voice_service, voice_state_2.voice_session_id, "Slot one.")
    assert voice_state_2.thread_id == thread_id
    assert agent.conversation_id_for(thread_id) == conversation_id
    assert len(agent.calls) == 4
    final_text = turn_2.done.payload["text"].lower()
    # Confirmation references everything collected across every prior turn,
    # from both transports - proof nothing was lost switching transports.
    assert "initial consultation" in final_text
    assert "next monday" in final_text
    assert "afternoon" in final_text
    assert "slot one" in final_text
    assert agent.state_for(thread_id) == {
        "service": "Initial Consultation",
        "date": "Next Monday",
        "period": "Afternoon",
        "slot": "Slot one",
    }

    # 13. Only "New Conversation" semantics (thread_id=None) start a fresh
    # thread; the original thread's state is untouched by it.
    fresh = agent.respond("What services do you offer?", session=object(), thread_id=None)
    assert fresh.thread_id != thread_id
    assert fresh.conversation_id != conversation_id
    assert agent.state_for(thread_id) == {
        "service": "Initial Consultation",
        "date": "Next Monday",
        "period": "Afternoon",
        "slot": "Slot one",
    }
    assert agent.history_for(thread_id) == [
        "I want to book an Initial Consultation.",
        "Next Monday.",
        "Afternoon.",
        "Slot one.",
    ]


def test_stop_web_call_does_not_reset_thread() -> None:
    """Closing (stopping) a voice session must not clear or reset its thread."""

    agent = StatefulBookingAgentService()
    voice_service = VoiceSessionService(agent)
    chat_result = agent.respond("I want to reschedule.", session=object(), thread_id=None)
    thread_id = chat_result.thread_id

    voice_state = voice_service.create_session(thread_id=thread_id)
    voice_service.close_session(voice_state.voice_session_id)

    # The conversation/thread is untouched by stopping the transport.
    assert agent.history_for(thread_id) == ["I want to reschedule."]
    continued = agent.respond("Tomorrow afternoon.", session=object(), thread_id=thread_id)
    assert continued.thread_id == thread_id
    assert continued.conversation_id == chat_result.conversation_id


def test_final_speech_transcript_invokes_agent_exactly_once() -> None:
    agent = StatefulBookingAgentService()
    voice_service = VoiceSessionService(agent)
    voice_state = voice_service.create_session(thread_id="thread-once")

    _commit_voice_transcript(voice_service, voice_state.voice_session_id, "I want to book an Initial Consultation.")

    assert len(agent.calls) == 1
    assert agent.calls[0]["message"] == "I want to book an Initial Consultation."


def test_partial_transcript_never_invokes_agent() -> None:
    agent = StatefulBookingAgentService()
    voice_service = VoiceSessionService(agent)
    voice_state = voice_service.create_session(thread_id="thread-partial")

    voice_service.start_listening(voice_state.voice_session_id)
    voice_service.accept_partial_transcript(voice_state.voice_session_id, "I want to")
    voice_service.accept_partial_transcript(voice_state.voice_session_id, "I want to book")

    assert agent.calls == []


def test_voice_session_lifecycle_is_independent_of_conversation_lifecycle() -> None:
    """Multiple voice_session_ids may come and go around one unchanged
    conversation_id/thread_id - the two lifecycles are decoupled."""

    agent = StatefulBookingAgentService()
    voice_service = VoiceSessionService(agent)
    chat_result = agent.respond("I want to book an Initial Consultation.", session=object(), thread_id=None)
    thread_id = chat_result.thread_id
    conversation_id = chat_result.conversation_id

    seen_voice_session_ids = set()
    for utterance in ("Next Monday.", "Afternoon.", "Slot one."):
        voice_state = voice_service.create_session(thread_id=thread_id)
        assert voice_state.voice_session_id not in seen_voice_session_ids
        seen_voice_session_ids.add(voice_state.voice_session_id)

        _commit_voice_transcript(voice_service, voice_state.voice_session_id, utterance)
        voice_service.close_session(voice_state.voice_session_id)

        assert agent.conversation_id_for(thread_id) == conversation_id

    assert len(seen_voice_session_ids) == 3
    assert len(agent.calls) == 4  # 1 chat turn + 3 voice turns, one conversation throughout
    assert agent.history_for(thread_id) == [
        "I want to book an Initial Consultation.",
        "Next Monday.",
        "Afternoon.",
        "Slot one.",
    ]
