"""Operator control UI and API tests."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api.routes.agent import get_conversation_agent_service
from app.api.routes.control import get_handoff_service, get_knowledge_service
from app.db.models import AIConversation, HumanHandoff, KnowledgeChunk, KnowledgeDocument, Organisation, User
from app.db.session import get_db_session
from app.main import create_app
from app.services.handoff import HumanHandoffService
from app.services.knowledge import KnowledgeRepository, KnowledgeSeedDocument, KnowledgeService
from tests.test_handoff import _seed_org, _session_factory


def test_control_index_static_assets_are_served() -> None:
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        html = client.get("/control/")
        css = client.get("/control/style.css")
        js = client.get("/control/app.js")

    assert html.status_code == 200
    assert "Techorin AI Receptionist" in html.text
    assert "Operator Control" in html.text
    assert "knowledge-question" in html.text
    assert "handoff-list" in html.text
    assert css.status_code == 200
    assert "--panel" in css.text
    assert js.status_code == 200
    assert 'const KNOWLEDGE_STATUS_ENDPOINT = "/control/api/knowledge/status";' in js.text
    assert 'const HANDOFFS_ENDPOINT = "/control/api/handoffs";' in js.text


def test_control_static_assets_do_not_expose_secret_names() -> None:
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        rendered = "\n".join(
            [
                client.get("/control/").text,
                client.get("/control/app.js").text,
                client.get("/control/style.css").text,
            ]
        )

    forbidden = ["GOOGLE_API_KEY", "TWILIO_AUTH_TOKEN", "DATABASE_URL", "GEMINI_API_KEY"]
    assert not any(secret_name in rendered for secret_name in forbidden)


def test_control_knowledge_status_and_search_use_real_database() -> None:
    Session = _session_factory()
    db = Session()
    organisation = _seed_org(db)
    KnowledgeRepository().upsert_document(
        db,
        organisation_id=organisation.id,
        document=KnowledgeSeedDocument(
            source_key="hours",
            title="Hours",
            category="hours",
            content="Demo opening hours are Monday to Friday from 09:00 to 17:00.",
            source_label="Operator test",
        ),
    )
    db.commit()
    knowledge_service = KnowledgeService(organisation_slug="techorin-demo")
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_db_session] = lambda: db
    app.dependency_overrides[get_knowledge_service] = lambda: knowledge_service
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        status = client.get("/control/api/knowledge/status")
        search = client.post(
            "/control/api/knowledge/search",
            json={"question": "What are your opening hours?"},
        )

    assert status.status_code == 200
    assert status.json()["document_count"] == 1
    assert status.json()["chunk_count"] == 1
    assert status.json()["categories"] == ["hours"]
    assert search.status_code == 200
    assert search.json()["fallback"] is False
    assert "Monday to Friday" in search.json()["answer"]
    assert search.json()["sources"][0]["title"] == "Hours"


def test_control_knowledge_search_rejects_empty_question() -> None:
    Session = _session_factory()
    db = Session()
    _seed_org(db)
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_db_session] = lambda: db
    app.dependency_overrides[get_knowledge_service] = lambda: KnowledgeService(
        organisation_slug="techorin-demo"
    )
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        response = client.post("/control/api/knowledge/search", json={"question": "  "})

    assert response.status_code == 422
    assert response.json()["detail"] == "Question is required."


def test_control_handoff_api_empty_queue_is_truthful() -> None:
    Session = _session_factory()
    db = Session()
    _seed_org(db)
    service = HumanHandoffService(organisation_slug="techorin-demo")
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_db_session] = lambda: db
    app.dependency_overrides[get_handoff_service] = lambda: service
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        response = client.get("/control/api/handoffs")

    assert response.status_code == 200
    assert response.json() == {"handoffs": []}
