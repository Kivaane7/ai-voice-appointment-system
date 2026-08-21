"""Tenant-scoped receptionist business knowledge retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.db.models.knowledge import KnowledgeChunk, KnowledgeDocument
from app.db.models.tenancy import Organisation

_STOPWORDS = {
    "a", "an", "and", "are", "at", "about", "can", "could", "do", "does",
    "for", "from", "have", "how", "i", "in", "is", "it", "me", "of",
    "on", "or", "our", "the", "to", "what", "where", "with", "you",
    "your", "tell", "please", "know",
}
_TRANSACTIONAL_TERMS = re.compile(
    r"\b(available|availability|slot|slots|tomorrow|today|book|booking|"
    r"appointment|reference|apt-|cancel|reschedule|confirmed|status|"
    r"my appointment|phone number)\b",
    re.IGNORECASE,
)
_KNOWLEDGE_TERMS = re.compile(
    r"\b(open|opening|hours?|location|located|address|parking|park|"
    r"policy|policies|price|pricing|cost|fee|fees|prepare|preparation|"
    r"bring|document|documents|faq|include|includes|included|about your services|"
    r"what does|describe|description)\b",
    re.IGNORECASE,
)
_UNKNOWN_BUSINESS_TERMS = re.compile(
    r"\b(?:do|can)\s+you\s+(?:provide|offer|have|allow|support)\b.*"
    r"\b(?:transport|airport|childcare|pet|pets?|passport|passports?|"
    r"visa|visas?|wheelchair|refund|refunds?|discount|discounts?)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class KnowledgeSeedDocument:
    source_key: str
    title: str
    category: str
    content: str
    source_label: str = "Demo seed knowledge"


@dataclass(frozen=True)
class KnowledgeSource:
    document_id: int
    title: str
    category: str
    source_label: str | None


@dataclass(frozen=True)
class KnowledgeHit:
    answer: str
    score: float
    source: KnowledgeSource


@dataclass(frozen=True)
class KnowledgeAnswer:
    answer: str
    hits: list[KnowledgeHit]
    fallback: bool = False

    @property
    def top_score(self) -> float:
        return self.hits[0].score if self.hits else 0.0


class KnowledgeRetriever(Protocol):
    def retrieve(
        self,
        *,
        session: Session,
        organisation_id: int,
        question: str,
        top_k: int,
    ) -> list[KnowledgeHit]:
        """Return ranked tenant-scoped knowledge hits."""


class KnowledgeRepository:
    """Persistence boundary for approved knowledge documents and chunks."""

    def organisation_id_for_slug(self, session: Session, slug: str) -> int | None:
        organisation = session.scalar(select(Organisation).where(Organisation.slug == slug))
        return organisation.id if organisation is not None else None

    def upsert_document(
        self,
        session: Session,
        *,
        organisation_id: int,
        document: KnowledgeSeedDocument,
    ) -> KnowledgeDocument:
        existing = session.scalar(
            select(KnowledgeDocument).where(
                KnowledgeDocument.organisation_id == organisation_id,
                KnowledgeDocument.source_key == document.source_key,
            )
        )
        if existing is None:
            existing = KnowledgeDocument(
                id=_sqlite_next_id(session, KnowledgeDocument),
                organisation_id=organisation_id,
                source_key=document.source_key,
                title=document.title,
                category=document.category,
                content=document.content,
                source_label=document.source_label,
            )
            session.add(existing)
            session.flush()
        else:
            existing.title = document.title
            existing.category = document.category
            existing.content = document.content
            existing.source_label = document.source_label
            existing.status = "ACTIVE"
        session.execute(delete(KnowledgeChunk).where(KnowledgeChunk.document_id == existing.id))
        next_chunk_id = _sqlite_next_id(session, KnowledgeChunk)
        for index, chunk_text in enumerate(chunk_texts(document.content)):
            session.add(
                KnowledgeChunk(
                    id=(next_chunk_id + index if next_chunk_id is not None else None),
                    organisation_id=organisation_id,
                    document_id=existing.id,
                    chunk_index=index,
                    category=document.category,
                    text=chunk_text,
                    token_count=len(_tokens(chunk_text)),
                )
            )
        return existing

    def stats(self, session: Session, organisation_id: int) -> dict[str, object]:
        document_count = session.scalar(
            select(func.count(KnowledgeDocument.id)).where(
                KnowledgeDocument.organisation_id == organisation_id,
                KnowledgeDocument.status == "ACTIVE",
            )
        ) or 0
        chunk_count = session.scalar(
            select(func.count(KnowledgeChunk.id)).where(
                KnowledgeChunk.organisation_id == organisation_id,
            )
        ) or 0
        categories = session.scalars(
            select(KnowledgeDocument.category)
            .where(
                KnowledgeDocument.organisation_id == organisation_id,
                KnowledgeDocument.status == "ACTIVE",
            )
            .distinct()
            .order_by(KnowledgeDocument.category)
        ).all()
        latest = session.scalar(
            select(func.max(KnowledgeDocument.updated_at)).where(
                KnowledgeDocument.organisation_id == organisation_id,
                KnowledgeDocument.status == "ACTIVE",
            )
        )
        return {
            "enabled": bool(document_count),
            "document_count": int(document_count),
            "chunk_count": int(chunk_count),
            "categories": list(categories),
            "latest_update": latest.isoformat() if isinstance(latest, datetime) else None,
        }


class LexicalKnowledgeRetriever:
    """Small deterministic local retriever behind the retriever abstraction."""

    def retrieve(
        self,
        *,
        session: Session,
        organisation_id: int,
        question: str,
        top_k: int,
    ) -> list[KnowledgeHit]:
        query_tokens = set(_tokens(question))
        if not query_tokens:
            return []
        rows = session.execute(
            select(KnowledgeChunk, KnowledgeDocument)
            .join(KnowledgeDocument, KnowledgeDocument.id == KnowledgeChunk.document_id)
            .where(
                KnowledgeChunk.organisation_id == organisation_id,
                KnowledgeDocument.status == "ACTIVE",
            )
        ).all()
        hits: list[KnowledgeHit] = []
        for chunk, document in rows:
            chunk_tokens = set(_tokens(f"{document.title} {document.category} {chunk.text}"))
            category_boost = 0.25 if document.category in _category_hints(question) else 0.0
            overlap = query_tokens & chunk_tokens
            if not overlap and not category_boost:
                continue
            score = len(overlap) / max(len(query_tokens), 1) + category_boost
            hits.append(
                KnowledgeHit(
                    answer=chunk.text,
                    score=round(score, 3),
                    source=KnowledgeSource(
                        document_id=document.id,
                        title=document.title,
                        category=document.category,
                        source_label=document.source_label,
                    ),
                )
            )
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:top_k]


class KnowledgeService:
    """Grounded informational knowledge boundary for the receptionist."""

    def __init__(
        self,
        *,
        organisation_slug: str,
        repository: KnowledgeRepository | None = None,
        retriever: KnowledgeRetriever | None = None,
        top_k: int = 3,
        min_score: float = 0.2,
    ) -> None:
        self._organisation_slug = organisation_slug
        self._repository = repository or KnowledgeRepository()
        self._retriever = retriever or LexicalKnowledgeRetriever()
        self._top_k = top_k
        self._min_score = min_score

    def should_answer(self, question: str) -> bool:
        """Return whether this is informational and safe for knowledge."""

        normalized = " ".join(question.casefold().split())
        if (
            not _KNOWLEDGE_TERMS.search(normalized)
            and not _UNKNOWN_BUSINESS_TERMS.search(normalized)
        ):
            return False
        if _TRANSACTIONAL_TERMS.search(normalized) and not re.search(
            r"\b(policy|price|pricing|cost|prepare|preparation|parking|location|"
            r"located|opening|hours|include|description|services)\b",
            normalized,
        ):
            return False
        return True

    def answer(self, *, session: Session, question: str) -> KnowledgeAnswer:
        organisation_id = self._repository.organisation_id_for_slug(
            session,
            self._organisation_slug,
        )
        if organisation_id is None:
            return self._fallback()
        hits = self._retriever.retrieve(
            session=session,
            organisation_id=organisation_id,
            question=question,
            top_k=self._top_k,
        )
        if not hits or hits[0].score < self._min_score:
            return self._fallback()
        requested_categories = _category_hints(question)
        grounded_hits = [
            hit
            for hit in hits
            if hit.score >= self._min_score and hit.source.category in requested_categories
        ]
        selected_hits = self._unique_category_hits(grounded_hits)
        # A raw lexical top score alone does not prove topical relevance
        # (e.g. "transport" can share enough common words with an unrelated
        # service description to clear min_score). Only content whose own
        # category matches what the question is actually asking about is
        # ever used as an answer; when nothing does - whether because no
        # category could be inferred from the question at all, or because
        # none of the retrieved hits matched the inferred category - that is
        # exactly the "no verified information" case, not a reason to
        # silently substitute the highest-scoring unrelated hit.
        if not selected_hits:
            return self._fallback()
        if len(selected_hits) == 1:
            top = selected_hits[0]
            return KnowledgeAnswer(
                answer=(
                    f"{top.answer}\n\n"
                    f"Source: {top.source.title} ({top.source.category})."
                ),
                hits=hits,
            )
        body = "\n\n".join(hit.answer for hit in selected_hits)
        sources = "; ".join(
            f"{hit.source.title} ({hit.source.category})" for hit in selected_hits
        )
        return KnowledgeAnswer(
            answer=f"{body}\n\nSources: {sources}.",
            hits=hits,
        )

    def stats(self, *, session: Session) -> dict[str, object]:
        organisation_id = self._repository.organisation_id_for_slug(
            session,
            self._organisation_slug,
        )
        if organisation_id is None:
            return {
                "enabled": False,
                "document_count": 0,
                "chunk_count": 0,
                "categories": [],
                "latest_update": None,
            }
        stats = self._repository.stats(session, organisation_id)
        stats["organisation_slug"] = self._organisation_slug
        return stats

    def _fallback(self) -> KnowledgeAnswer:
        return KnowledgeAnswer(
            answer=(
                "I don't have verified business information for that yet. "
                "I can still help with services, availability, booking, viewing, "
                "cancellation, or rescheduling."
            ),
            hits=[],
            fallback=True,
        )

    @staticmethod
    def _unique_category_hits(hits: list[KnowledgeHit]) -> list[KnowledgeHit]:
        selected: list[KnowledgeHit] = []
        seen: set[str] = set()
        for hit in hits:
            if hit.source.category in seen:
                continue
            selected.append(hit)
            seen.add(hit.source.category)
        return selected


def chunk_texts(content: str, *, max_words: int = 80) -> list[str]:
    words = content.split()
    if len(words) <= max_words:
        return [content.strip()]
    chunks: list[str] = []
    for index in range(0, len(words), max_words):
        chunks.append(" ".join(words[index : index + max_words]).strip())
    return chunks


def _tokens(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+", text.casefold())
        if len(token) > 1 and token not in _STOPWORDS
    ]


def _category_hints(question: str) -> set[str]:
    normalized = question.casefold()
    hints: set[str] = set()
    if re.search(r"\b(opening|hours?)\b", normalized):
        hints.add("hours")
    if re.search(r"\b(location|located|address)\b", normalized):
        hints.add("location")
    if re.search(r"\bparking|park\b", normalized):
        hints.add("parking")
    if re.search(r"\b(cancel|cancellation|policy)\b", normalized):
        hints.add("policy")
    if re.search(r"\b(price|pricing|cost|fee)\b", normalized):
        hints.add("pricing")
    if re.search(r"\b(prepare|preparation|bring|document)\b", normalized):
        hints.add("preparation")
    if re.search(r"\b(initial consultation|document review|follow-up|follow up|service)\b", normalized):
        hints.add("service")
    return hints


def _sqlite_next_id(session: Session, model: type) -> int | None:
    bind = session.get_bind()
    if bind.dialect.name != "sqlite":
        return None
    current = session.scalar(select(func.max(model.id))) or 0
    return int(current) + 1


DEMO_KNOWLEDGE_DOCUMENTS = [
    KnowledgeSeedDocument(
        source_key="demo-opening-hours",
        title="Demo opening hours",
        category="hours",
        content=(
            "Demonstration knowledge: the demo appointment service is shown as "
            "open Monday to Friday from 09:00 to 17:00 Asia/Colombo time. "
            "Weekend availability is not part of the demo seed knowledge."
        ),
    ),
    KnowledgeSeedDocument(
        source_key="demo-location",
        title="Demo location",
        category="location",
        content=(
            "Demonstration knowledge: appointments are shown at Main Demo Office, "
            "a fictional demonstration location used only for TL review and testing."
        ),
    ),
    KnowledgeSeedDocument(
        source_key="demo-parking",
        title="Demo parking guidance",
        category="parking",
        content=(
            "Demonstration knowledge: limited visitor parking is shown as available "
            "near the Main Demo Office. Customers should arrive a few minutes early."
        ),
    ),
    KnowledgeSeedDocument(
        source_key="demo-initial-consultation",
        title="Initial Consultation demo description",
        category="service",
        content=(
            "Demonstration knowledge: Initial Consultation is a 60 minute first "
            "discussion to understand the customer's requirements and next steps."
        ),
    ),
    KnowledgeSeedDocument(
        source_key="demo-document-review",
        title="Document Review demo description",
        category="service",
        content=(
            "Demonstration knowledge: Document Review is a 45 minute structured "
            "review of customer-provided documents."
        ),
    ),
    KnowledgeSeedDocument(
        source_key="demo-follow-up-session",
        title="Follow-up Session demo description",
        category="service",
        content=(
            "Demonstration knowledge: Follow-up Session is a 30 minute continuation "
            "for an existing service request or earlier appointment."
        ),
    ),
    KnowledgeSeedDocument(
        source_key="demo-cancellation-policy",
        title="Demo cancellation policy",
        category="policy",
        content=(
            "Demonstration knowledge: customers should cancel or reschedule as early "
            "as possible. The demo does not define real fees or legal policy."
        ),
    ),
    KnowledgeSeedDocument(
        source_key="demo-preparation",
        title="Demo preparation instructions",
        category="preparation",
        content=(
            "Demonstration knowledge: customers should bring any relevant notes, "
            "references, and documents needed for the appointment topic."
        ),
    ),
    KnowledgeSeedDocument(
        source_key="demo-pricing",
        title="Demo pricing information",
        category="pricing",
        content=(
            "Demonstration knowledge: pricing is not final in this demo. The "
            "assistant can describe services but should not promise real prices."
        ),
    ),
]
