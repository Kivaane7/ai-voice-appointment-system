"""Tenant-scoped business knowledge retrieval and routing tests."""

from __future__ import annotations

from types import SimpleNamespace

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.db.base import Base
from app.db.models import (
    AIConversation,
    AIEvent,
    AIMessage,
    KnowledgeChunk,
    KnowledgeDocument,
    Organisation,
    User,
)
from app.services.agent import ConversationAgentService
from app.agent.booking import BookingFlowState
from app.services.booking_conversation import BookingConversationService
from app.services.knowledge import (
    DEMO_KNOWLEDGE_DOCUMENTS,
    KnowledgeHit,
    KnowledgeRepository,
    KnowledgeSeedDocument,
    KnowledgeService,
    KnowledgeSource,
)
from app.services.customer_input import CustomerInputError


class EchoGraph:
    """Return application responses exactly like the production graph seam."""

    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}
        self.calls: list[dict[str, object]] = []

    def get_state(self, config: object) -> object:
        del config
        return SimpleNamespace(values=self.values, tasks=())

    def invoke(self, input: object, config: object | None = None) -> dict[str, object]:
        del config
        assert isinstance(input, dict)
        self.calls.append(input)
        return {"response": input.get("application_response") or "model fallback"}


def _session_factory():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(
        engine,
        tables=[
            Organisation.__table__,
            User.__table__,
            AIConversation.__table__,
            AIMessage.__table__,
            AIEvent.__table__,
            KnowledgeDocument.__table__,
            KnowledgeChunk.__table__,
        ],
    )
    return sessionmaker(bind=engine)


def _seed(session, *, slug: str = "techorin-demo") -> Organisation:
    organisation = Organisation(
        id=1 if slug == "techorin-demo" else 2,
        name=f"Demo {slug}",
        slug=slug,
        timezone="Asia/Colombo",
    )
    session.add(organisation)
    session.flush()
    repository = KnowledgeRepository()
    for document in DEMO_KNOWLEDGE_DOCUMENTS:
        repository.upsert_document(
            session,
            organisation_id=organisation.id,
            document=document,
        )
    session.commit()
    return organisation


def test_opening_hours_retrieval_returns_source_metadata() -> None:
    Session = _session_factory()
    with Session() as session:
        _seed(session)
        service = KnowledgeService(organisation_slug="techorin-demo")

        answer = service.answer(session=session, question="What are your opening hours?")

    assert not answer.fallback
    assert "Monday to Friday" in answer.answer
    assert answer.hits[0].source.category == "hours"
    assert "Source: Demo opening hours" in answer.answer


def test_location_service_and_cancellation_policy_retrieval() -> None:
    Session = _session_factory()
    with Session() as session:
        _seed(session)
        service = KnowledgeService(organisation_slug="techorin-demo")

        location = service.answer(session=session, question="Where are you located?")
        initial = service.answer(
            session=session,
            question="What does Initial Consultation include?",
        )
        policy = service.answer(session=session, question="What is your cancellation policy?")

    assert "Main Demo Office" in location.answer
    assert "60 minute" in initial.answer
    assert "cancel or reschedule as early as possible" in policy.answer


def test_compound_location_and_parking_question_returns_both_grounded_facts() -> None:
    Session = _session_factory()
    with Session() as session:
        _seed(session)
        service = KnowledgeService(organisation_slug="techorin-demo")

        answer = service.answer(
            session=session,
            question="i wanna know about the location and wonder if you got parking facility",
        )

    assert not answer.fallback
    assert "Main Demo Office" in answer.answer
    assert "visitor parking" in answer.answer
    assert "Demo location" in answer.answer
    assert "Demo parking guidance" in answer.answer


def test_tenant_isolation_blocks_other_organisation_knowledge() -> None:
    Session = _session_factory()
    with Session() as session:
        _seed(session, slug="tenant-a")
        other = Organisation(id=3, name="Other", slug="tenant-b", timezone="Asia/Colombo")
        session.add(other)
        session.flush()
        KnowledgeRepository().upsert_document(
            session,
            organisation_id=other.id,
            document=KnowledgeSeedDocument(
                source_key="private-hours",
                title="Other tenant hours",
                category="hours",
                content="Other tenant opens at midnight.",
            ),
        )
        session.commit()

        answer = KnowledgeService(organisation_slug="tenant-a").answer(
            session=session,
            question="What are your opening hours?",
        )

    assert "midnight" not in answer.answer
    assert "Monday to Friday" in answer.answer


def test_unknown_and_unrelated_questions_use_safe_fallback() -> None:
    Session = _session_factory()
    with Session() as session:
        _seed(session)
        service = KnowledgeService(organisation_slug="techorin-demo")

        unknown = service.answer(session=session, question="Do you validate passports?")
        transport = service.answer(
            session=session,
            question="Do you provide free airport transport?",
        )

    assert unknown.fallback
    assert "verified business information" in unknown.answer
    assert transport.fallback
    assert "verified business information" in transport.answer
    assert not service.should_answer("who is vijay")


class _FixedScoreRetriever:
    """Deterministic retriever returning one attacker-controlled top hit -
    used to reproduce the exact bug condition regardless of real lexical
    scoring: a hit whose score clears min_score but whose category does not
    match anything the question is actually asking about."""

    def __init__(self, hits: list[KnowledgeHit]) -> None:
        self._hits = hits

    def retrieve(self, *, session, organisation_id, question, top_k):
        del session, organisation_id, question, top_k
        return self._hits


def test_unrelated_top_hit_is_not_used_when_no_category_matches() -> None:
    """Regression: a top hit that clears the raw score gate but whose
    category has nothing to do with the question (e.g. a service
    description hit for a transport-policy question) must never be
    substituted in as the answer - it must fall back to the safe
    'not verified' response instead."""

    unrelated_hit = KnowledgeHit(
        answer="Initial Consultation is a 60 minute first discussion.",
        score=0.9,
        source=KnowledgeSource(
            document_id=1,
            title="Initial Consultation service",
            category="service",
            source_label="Demo seed knowledge",
        ),
    )
    service = KnowledgeService(
        organisation_slug="techorin-demo",
        retriever=_FixedScoreRetriever([unrelated_hit]),
    )
    Session = _session_factory()
    with Session() as session:
        _seed(session)
        answer = service.answer(
            session=session,
            question="Do you provide free customer transport?",
        )

    assert answer.fallback
    assert "verified business information" in answer.answer
    assert "Initial Consultation" not in answer.answer


def test_unrelated_top_hit_still_used_when_question_category_matches() -> None:
    """A genuinely category-matching hit must still be used as before -
    the fix only removes the unsafe blanket top-hit fallback, it does not
    make grounded answers stricter than before."""

    hours_hit = KnowledgeHit(
        answer="Open Monday to Friday from 09:00 to 17:00.",
        score=0.9,
        source=KnowledgeSource(
            document_id=2,
            title="Demo opening hours",
            category="hours",
            source_label="Demo seed knowledge",
        ),
    )
    service = KnowledgeService(
        organisation_slug="techorin-demo",
        retriever=_FixedScoreRetriever([hours_hit]),
    )
    Session = _session_factory()
    with Session() as session:
        _seed(session)
        answer = service.answer(session=session, question="What are your opening hours?")

    assert not answer.fallback
    assert "Monday to Friday" in answer.answer


def test_another_unsupported_business_question_uses_safe_fallback() -> None:
    """The fix generalizes beyond transport - any business-policy question
    with no matching verified category gets the same safe fallback."""

    Session = _session_factory()
    with Session() as session:
        _seed(session)
        service = KnowledgeService(organisation_slug="techorin-demo")

        answer = service.answer(
            session=session,
            question="Do you offer wheelchair access?",
        )

    assert answer.fallback
    assert "verified business information" in answer.answer


def test_transactional_truth_requests_are_not_routed_to_knowledge() -> None:
    service = KnowledgeService(organisation_slug="techorin-demo")

    assert not service.should_answer("What times are available tomorrow?")
    assert not service.should_answer("Is APT-123 confirmed?")
    assert not service.should_answer("Can you cancel my appointment?")
    assert service.should_answer("What does Initial Consultation include?")


def test_conversation_agent_uses_knowledge_without_model_fallback() -> None:
    Session = _session_factory()
    graph = EchoGraph()
    with Session() as session:
        _seed(session)
        service = ConversationAgentService(
            graph=graph,
            provider="test",
            model_name="deterministic",
            knowledge_service=KnowledgeService(organisation_slug="techorin-demo"),
        )

        result = service.respond("Do you have parking?", session=session)

    assert "visitor parking" in result.response
    assert "Demonstration knowledge:" not in result.response
    assert "Source:" not in result.response
    assert graph.calls[-1]["application_response"] == result.response


def test_customer_compound_knowledge_answer_has_no_retrieval_metadata() -> None:
    Session = _session_factory()
    graph = EchoGraph()
    with Session() as session:
        _seed(session)
        service = ConversationAgentService(
            graph=graph,
            provider="test",
            model_name="deterministic",
            knowledge_service=KnowledgeService(organisation_slug="techorin-demo"),
        )

        result = service.respond(
            "Where are you located and do you have parking?",
            session=session,
        )

    assert "Main Demo Office" in result.response
    assert "visitor parking" in result.response
    assert "Source:" not in result.response
    assert "Sources:" not in result.response
    assert "score" not in result.response.casefold()
    assert "Demo parking guidance" not in result.response
    assert "Demo location" not in result.response


def test_knowledge_interruption_preserves_active_booking_workflow() -> None:
    Session = _session_factory()
    graph = EchoGraph(
        {
            "booking_flow": {
                "active": True,
                "service_name": "Initial Consultation",
            }
        }
    )
    with Session() as session:
        _seed(session)
        conversation = AIConversation(id=1, thread_id="thread-a", status="active")
        session.add(conversation)
        session.commit()
        service = ConversationAgentService(
            graph=graph,
            provider="test",
            model_name="deterministic",
            knowledge_service=KnowledgeService(organisation_slug="techorin-demo"),
        )

        result = service.respond(
            "Where are you located?",
            session=session,
            thread_id="thread-a",
        )

    assert "Main Demo Office" in result.response
    assert graph.calls[-1]["application_response"] == result.response
    assert "booking_flow" not in graph.calls[-1]


def test_knowledge_interruption_restates_booking_name_stage() -> None:
    Session = _session_factory()
    graph = EchoGraph(
        {
            "booking_flow": {
                "active": True,
                "service_id": 1,
                "service_name": "Initial Consultation",
                "date_preference": "2026-08-11",
                "time_preference": "evening",
                "displayed_options": [{"ordinal": 1}],
                "selected_slot": {"staff_name": "Asha Perera"},
                "customer_name": None,
                "customer_phone": None,
            }
        }
    )
    with Session() as session:
        _seed(session)
        conversation = AIConversation(id=1, thread_id="thread-a", status="active")
        session.add(conversation)
        session.commit()
        service = ConversationAgentService(
            graph=graph,
            provider="test",
            model_name="deterministic",
            knowledge_service=KnowledgeService(organisation_slug="techorin-demo"),
        )

        result = service.respond(
            "Do you have parking?",
            session=session,
            thread_id="thread-a",
        )

    assert "visitor parking" in result.response
    assert "What name should I use for this appointment?" in result.response
    assert graph.calls[-1]["application_response"] == result.response
    assert "booking_flow" not in graph.calls[-1]


def test_knowledge_interruption_restates_booking_phone_stage() -> None:
    Session = _session_factory()
    graph = EchoGraph(
        {
            "booking_flow": {
                "active": True,
                "service_id": 1,
                "service_name": "Initial Consultation",
                "date_preference": "2026-08-11",
                "time_preference": "evening",
                "displayed_options": [{"ordinal": 1}],
                "selected_slot": {"staff_name": "Asha Perera"},
                "customer_name": "Kivaane",
                "customer_phone": None,
            }
        }
    )
    with Session() as session:
        _seed(session)
        conversation = AIConversation(id=1, thread_id="thread-a", status="active")
        session.add(conversation)
        session.commit()
        service = ConversationAgentService(
            graph=graph,
            provider="test",
            model_name="deterministic",
            knowledge_service=KnowledgeService(organisation_slug="techorin-demo"),
        )

        result = service.respond(
            "What are your opening hours?",
            session=session,
            thread_id="thread-a",
        )

    assert "Monday to Friday" in result.response
    assert "What phone number should I use for the booking?" in result.response
    assert graph.calls[-1]["application_response"] == result.response


def test_service_description_uses_knowledge_but_service_catalog_still_defers() -> None:
    Session = _session_factory()
    graph = EchoGraph()
    with Session() as session:
        _seed(session)
        service = ConversationAgentService(
            graph=graph,
            provider="test",
            model_name="deterministic",
            knowledge_service=KnowledgeService(organisation_slug="techorin-demo"),
        )

        description = service.respond(
            "What does Initial Consultation include?",
            session=session,
        )
        catalog = service.respond("What services do you have?", session=session)

    assert "60 minute first discussion" in description.response
    assert catalog.response == "model fallback"


def test_compound_name_and_phone_keeps_only_customer_name() -> None:
    service = BookingConversationService(
        organisation_slug="techorin-demo",
        business_timezone="Asia/Colombo",
        demo_phone_region="LK",
    )

    name, phone = service._extract_customer_name_and_phone(
        "Kivaane and my contact number is 0768799746",
        BookingFlowState.new_conversation(),
    )

    assert name == "Kivaane"
    assert phone == "+94768799746"


def test_customer_name_wrappers_are_removed_without_damaging_real_names() -> None:
    assert BookingConversationService._customer_name("name kivaane") == "Kivaane"
    assert BookingConversationService._customer_name("my name is Kivaane") == "Kivaane"
    assert BookingConversationService._customer_name("I'm Kivaane") == "Kivaane"
    assert BookingConversationService._customer_name("use Kivaane") == "Kivaane"
    assert BookingConversationService._customer_name("Kivaane please") == "Kivaane"
    assert BookingConversationService._customer_name("Mary Anne Silva") == "Mary Anne Silva"
    assert BookingConversationService._customer_name("Anne Marie Perera") == "Anne Marie Perera"
    try:
        BookingConversationService._customer_name("Do you have parking?")
    except CustomerInputError:
        pass
    else:  # pragma: no cover - explicit failure path
        raise AssertionError("FAQ text must not be accepted as a customer name")


def test_knowledge_stats_report_documents_chunks_and_categories() -> None:
    Session = _session_factory()
    with Session() as session:
        organisation = _seed(session)
        stats = KnowledgeRepository().stats(session, organisation.id)
        documents = session.scalars(select(KnowledgeDocument)).all()

    assert stats["enabled"] is True
    assert stats["document_count"] == len(DEMO_KNOWLEDGE_DOCUMENTS)
    assert stats["chunk_count"] >= stats["document_count"]
    assert "hours" in stats["categories"]
    assert len(documents) == len(DEMO_KNOWLEDGE_DOCUMENTS)
