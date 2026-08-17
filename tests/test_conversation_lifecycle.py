"""Focused tests for conversation lifecycle boundaries and transcript isolation."""

from datetime import datetime, timezone
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models.ai import AIConversation, AIMessage, ConversationOutcome
from app.db.models.handoff import HumanHandoff
from app.db.models.tenancy import Organisation
from app.db.session import get_db_session
from app.main import create_app
from app.services.outcomes import ConversationOutcomeService
from tests.test_operations_observability import _outcome_session_factory


def test_agent_generates_distinct_thread_ids_for_new_conversations(tmp_path) -> None:
    """Each request without a thread_id creates a new isolated conversation."""
    app = create_app()
    with TestClient(app) as client:
        res1 = client.post("/agent/message", json={"message": "Hello, my name is Alice."})
        assert res1.status_code == 200
        data1 = res1.json()
        thread_id_1 = data1["thread_id"]
        conv_id_1 = data1["conversation_id"]

        res2 = client.post("/agent/message", json={"message": "Hello, my name is Bob."})
        assert res2.status_code == 200
        data2 = res2.json()
        thread_id_2 = data2["thread_id"]
        conv_id_2 = data2["conversation_id"]

        assert thread_id_1 != thread_id_2
        assert conv_id_1 != conv_id_2


def test_transcript_isolation_between_distinct_threads(tmp_path) -> None:
    """Messages from one thread do not contaminate another thread's history or detail view."""
    app = create_app()
    with TestClient(app) as client:
        # Thread 1
        res1 = client.post("/agent/message", json={"message": "I need teeth cleaning for Alice."})
        assert res1.status_code == 200
        thread_1 = res1.json()["thread_id"]

        res1_cont = client.post(
            "/agent/message",
            json={"message": "My phone number is 07700900001.", "thread_id": thread_1},
        )
        assert res1_cont.status_code == 200

        # Thread 2 (started anew without thread_id)
        res2 = client.post("/agent/message", json={"message": "I need teeth whitening for Bob."})
        assert res2.status_code == 200
        thread_2 = res2.json()["thread_id"]

        assert thread_1 != thread_2

        # Check detail API for thread 1
        detail_1 = client.get(f"/control/api/conversations/{thread_1}")
        assert detail_1.status_code == 200
        data_1 = detail_1.json()
        messages_1 = [m["content"] for m in data_1["messages"]]
        assert any("Alice" in m for m in messages_1)
        assert not any("Bob" in m for m in messages_1)

        # Check detail API for thread 2
        detail_2 = client.get(f"/control/api/conversations/{thread_2}")
        assert detail_2.status_code == 200
        data_2 = detail_2.json()
        messages_2 = [m["content"] for m in data_2["messages"]]
        assert any("Bob" in m for m in messages_2)
        assert not any("Alice" in m for m in messages_2)


def test_workflow_state_does_not_bleed_across_new_conversation_boundary(tmp_path) -> None:
    """Stateful graphs in thread A do not contaminate thread B."""
    app = create_app()
    with TestClient(app) as client:
        # Start Thread A
        res_a = client.post(
            "/agent/message",
            json={"message": "I want to reschedule an appointment."},
        )
        assert res_a.status_code == 200
        thread_a = res_a.json()["thread_id"]

        # Start Thread B (new conversation reset)
        res_b = client.post(
            "/agent/message",
            json={"message": "What services do you offer?"},
        )
        assert res_b.status_code == 200
        thread_b = res_b.json()["thread_id"]
        assert thread_a != thread_b

        # Thread B receives normal service info without being stuck in reschedule flow
        resp_b_text = res_b.json()["response"].lower()
        assert "service" in resp_b_text or "dental" in resp_b_text or "help" in resp_b_text or "offer" in resp_b_text


def test_outcome_and_handoff_association_isolated_to_originating_thread() -> None:
    """Outcomes and handoffs recorded in thread A are never associated with thread B."""
    SessionFactory = _outcome_session_factory()

    with SessionFactory() as session:
        org = Organisation(id=1, name="Techorin", slug="techorin", timezone="Asia/Colombo")
        session.add(org)
        session.commit()

        service = ConversationOutcomeService(organisation_slug="techorin")

        # Create two distinct conversations
        conv_a = AIConversation(id=101, thread_id="thread-aaa-111", status="active")
        conv_b = AIConversation(id=102, thread_id="thread-bbb-222", status="active")
        session.add_all([conv_a, conv_b])
        session.flush()

        # Record handoff for thread A
        handoff_a = HumanHandoff(
            id=201,
            organisation_id=1,
            conversation_id=conv_a.id,
            thread_id=conv_a.thread_id,
            channel="CHAT",
            status="REQUESTED",
            reason="COMPLEX_QUERY",
            customer_reference="07700900001",
        )
        session.add(handoff_a)
        session.flush()

        service.record_outcome(
            session,
            thread_id=conv_a.thread_id,
            outcome_type="HANDOFF_REQUESTED",
            status="SUCCESS",
            handoff_id=handoff_a.id,
            idempotency_key="handoff_201",
        )
        session.commit()

        # Check detail for Thread A
        detail_a = service.get_conversation_detail(session, thread_id=conv_a.thread_id)
        assert detail_a is not None
        assert detail_a.outcome_type == "HANDOFF_REQUESTED"
        assert detail_a.handoff_id == 201

        # Check detail for Thread B
        detail_b = service.get_conversation_detail(session, thread_id=conv_b.thread_id)
        assert detail_b is not None
        assert detail_b.outcome_type == "NO_ACTION"
        assert detail_b.handoff_id is None


def test_client_demo_app_js_lifecycle_contracts() -> None:
    """Verify demo app.js handles conversation lifecycle, reset, and transcript persistence."""
    app = create_app()
    with TestClient(app) as client:
        res = client.get("/demo/app.js")
        assert res.status_code == 200
        js = res.text

        # Constant definitions
        assert 'const STORAGE_KEY_THREAD = "appointment_thread_id";' in js
        assert 'const STORAGE_KEY_TRANSCRIPT = "appointment_chat_transcript";' in js

        # Reset handling
        assert "function resetConversation()" in js
        assert "currentThreadId = null;" in js
        assert "sessionStorage.removeItem(STORAGE_KEY_THREAD);" in js
        assert "sessionStorage.removeItem(STORAGE_KEY_TRANSCRIPT);" in js

        # Persistence helpers
        assert "function saveTranscriptToStorage()" in js
        assert "function loadTranscriptFromStorage()" in js

        # Fresh vs restore logic on initialization
        assert "loadTranscriptFromStorage()" in js
        assert "sessionStorage.getItem(STORAGE_KEY_THREAD)" in js
