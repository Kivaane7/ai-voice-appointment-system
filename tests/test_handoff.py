"""Durable human handoff tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes.agent import get_conversation_agent_service
from app.api.routes.control import get_handoff_service
from app.db.base import Base
from app.db.models import (
    AIConversation,
    AIEvent,
    AIMessage,
    HumanHandoff,
    KnowledgeChunk,
    KnowledgeDocument,
    Organisation,
    User,
)
from app.db.session import get_db_session
from app.main import create_app
from app.services.agent import ConversationAgentService
from app.services.handoff import HumanHandoffError, HumanHandoffService
from app.services.knowledge import KnowledgeRepository, KnowledgeService
from tests.test_knowledge_service import EchoGraph


def _session_factory():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(
        engine,
        tables=[
            Organisation.__table__,
            User.__table__,
            AIConversation.__table__,
            AIMessage.__table__,
            AIEvent.__table__,
            HumanHandoff.__table__,
            KnowledgeDocument.__table__,
            KnowledgeChunk.__table__,
        ],
    )
    return sessionmaker(bind=engine, autoflush=True, expire_on_commit=False)


def _seed_org(session, *, slug: str = "techorin-demo", id_: int = 1) -> Organisation:
    organisation = Organisation(id=id_, name=slug, slug=slug, timezone="Asia/Colombo")
    session.add(organisation)
    session.commit()
    return organisation


def test_explicit_human_request_phrases_are_supported() -> None:
    assert HumanHandoffService.is_explicit_request("I want to speak to someone")
    assert HumanHandoffService.is_explicit_request("Can I talk to a person?")
    assert HumanHandoffService.is_explicit_request("I need a human")
    assert HumanHandoffService.is_explicit_request("Please connect me to staff")


def test_handoff_persistence_and_idempotent_repeated_request() -> None:
    Session = _session_factory()
    with Session() as session:
        _seed_org(session)
        conversation = AIConversation(id=1, thread_id="thread-a", status="active")
        session.add(conversation)
        session.commit()
        service = HumanHandoffService(organisation_slug="techorin-demo")

        first = service.request_handoff(
            session=session,
            conversation_id=1,
            thread_id="thread-a",
            channel="CHAT",
            reason="CUSTOMER_REQUESTED_HUMAN",
            context_summary="I need a human",
        )
        second = service.request_handoff(
            session=session,
            conversation_id=1,
            thread_id="thread-a",
            channel="CHAT",
            reason="CUSTOMER_REQUESTED_HUMAN",
        )
        session.commit()

    assert first.created is True
    assert second.created is False
    assert first.handoff.id == second.handoff.id


def test_handoff_tenant_isolation() -> None:
    Session = _session_factory()
    with Session() as session:
        _seed_org(session, slug="tenant-a", id_=1)
        _seed_org(session, slug="tenant-b", id_=2)
        service_a = HumanHandoffService(organisation_slug="tenant-a")
        service_a.request_handoff(
            session=session,
            conversation_id=1,
            thread_id="thread-a",
            channel="CHAT",
            reason="CUSTOMER_REQUESTED_HUMAN",
        )
        session.commit()

        assert len(service_a.list_handoffs(session=session)) == 1
        assert HumanHandoffService(organisation_slug="tenant-b").list_handoffs(
            session=session
        ) == []


def test_acknowledge_resolve_and_invalid_transition() -> None:
    Session = _session_factory()
    with Session() as session:
        _seed_org(session)
        service = HumanHandoffService(organisation_slug="techorin-demo")
        result = service.request_handoff(
            session=session,
            conversation_id=1,
            thread_id="thread-a",
            channel="CHAT",
            reason="CUSTOMER_REQUESTED_HUMAN",
        )

        acknowledged = service.acknowledge(session=session, handoff_id=result.handoff.id)
        resolved = service.resolve(session=session, handoff_id=result.handoff.id)

        with pytest.raises(HumanHandoffError):
            service.acknowledge(session=session, handoff_id=result.handoff.id)

    assert acknowledged.status == "RESOLVED"
    assert resolved.status == "RESOLVED"
    assert resolved.acknowledged_at is not None
    assert resolved.resolved_at is not None


def test_agent_creates_handoff_and_does_not_continue_active_booking() -> None:
    Session = _session_factory()
    graph = EchoGraph({"booking_flow": {"active": True, "service_name": "Initial Consultation"}})
    with Session() as session:
        _seed_org(session)
        conversation = AIConversation(id=1, thread_id="thread-a", status="active")
        session.add(conversation)
        session.commit()
        service = ConversationAgentService(
            graph=graph,
            provider="test",
            model_name="deterministic",
            handoff_service=HumanHandoffService(organisation_slug="techorin-demo"),
        )

        result = service.respond(
            "I want to speak to a person",
            session=session,
            thread_id="thread-a",
        )
        handoffs = session.scalars(select(HumanHandoff)).all()

    assert "requested assistance" in result.response
    assert len(handoffs) == 1
    assert handoffs[0].status == "REQUESTED"
    assert "booking_flow" not in graph.calls[-1]


def test_ordinary_knowledge_request_does_not_create_handoff() -> None:
    Session = _session_factory()
    with Session() as session:
        organisation = _seed_org(session)
        KnowledgeRepository().upsert_document(
            session,
            organisation_id=organisation.id,
            document=SimpleNamespace(
                source_key="hours",
                title="Hours",
                category="hours",
                content="Demo hours are Monday to Friday.",
                source_label="Test",
            ),
        )
        service = ConversationAgentService(
            graph=EchoGraph(),
            provider="test",
            model_name="deterministic",
            knowledge_service=KnowledgeService(organisation_slug="techorin-demo"),
            handoff_service=HumanHandoffService(organisation_slug="techorin-demo"),
        )

        service.respond("What are your opening hours?", session=session)

        assert session.scalars(select(HumanHandoff)).all() == []


def test_control_handoff_api_lists_acknowledges_and_resolves() -> None:
    Session = _session_factory()
    db = Session()
    _seed_org(db)
    service = HumanHandoffService(organisation_slug="techorin-demo")
    created = service.request_handoff(
        session=db,
        conversation_id=1,
        thread_id="thread-a",
        channel="CHAT",
        reason="CUSTOMER_REQUESTED_HUMAN",
    )
    db.commit()
    app = create_app(runtime_factory=lambda _: SimpleNamespace(close=lambda: None))
    app.dependency_overrides[get_db_session] = lambda: db
    app.dependency_overrides[get_handoff_service] = lambda: service
    app.dependency_overrides[get_conversation_agent_service] = lambda: object()

    with TestClient(app) as client:
        listed = client.get("/control/api/handoffs")
        acknowledged = client.post(
            f"/control/api/handoffs/{created.handoff.id}/acknowledge"
        )
        resolved = client.post(f"/control/api/handoffs/{created.handoff.id}/resolve")

    assert listed.status_code == 200
    assert listed.json()["handoffs"][0]["status"] == "REQUESTED"
    assert acknowledged.json()["status"] == "ACKNOWLEDGED"
    assert resolved.json()["status"] == "RESOLVED"
