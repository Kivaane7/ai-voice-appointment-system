"""Conversation-aware agent orchestration and persistence."""

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol
from uuid import uuid4

from langgraph.types import Command
from sqlalchemy import select
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.agent.confirmation import (
    parse_confirmation_decision,
    decide_confirmation_with_context,
)
from app.agent.cancellation_confirmation import decide_cancellation_with_context
from app.agent.rescheduling_confirmation import decide_reschedule_with_context
from app.agent.graph import HistoryMessage
from app.agent.booking import BookingFlowState
from app.agent.cancellation import CancellationFlowState
from app.agent.cancellation import VerifiedAppointment
from app.agent.rescheduling import RescheduleFlowState
from app.db.models import AIConversation, AIEvent, AIMessage
from app.services.booking_conversation import BookingConversationService
from app.services.customer_input import apply_relative_phone_digit_correction
from app.services.cancellation_conversation import CancellationConversationService
from app.services.conversation_boundaries import appointment_scope_boundary_response
from app.services.display_formatting import friendly_date, friendly_time, friendly_time_range
from app.services.handoff import HumanHandoffService
from app.services.knowledge import KnowledgeService
from app.services.outcomes import ConversationOutcomeService
from app.services.rescheduling_conversation import RescheduleConversationService

logger = logging.getLogger(__name__)

# Same-thread retrospective appointment questions ("What appointment did I
# just book?", "Which appointment time did I choose?", "When is my
# appointment?", "What are the details of the appointment we just made?").
# Matched narrowly enough to not fire on new-booking requests or unrelated
# questions - see _is_appointment_recall_question.
_APPOINTMENT_RECALL_PATTERN = re.compile(
    r"("
    r"\b(?:what|which)\b.{0,25}\b(?:did|have|has)\b.{0,20}\b(?:i|we|you)\b"
    r".{0,25}\b(?:book(?:ed)?|choose|chosen|chose|select(?:ed)?|pick(?:ed)?|made|make)\b"
    r"|\bwhen\s+is\s+my\s+appointment\b"
    r"|\bwhat\s+time\s+is\s+my\s+appointment\b"
    r"|\b(?:details?|information)\b.{0,15}\b(?:of|for|about)\b.{0,10}\bappointment\b"
    r"|\bmy\s+appointment\b.{0,15}\b(?:details?|time|reference)\b"
    r")",
    re.IGNORECASE,
)


class AgentGraph(Protocol):
    """Minimum compiled graph behavior required by the service."""

    def invoke(
        self,
        input: object,
        config: object | None = None,
    ) -> dict[str, object]:
        """Execute one graph turn."""

    def get_state(self, config: object) -> object:
        """Return the checkpoint snapshot for one thread."""


class AgentExecutionError(RuntimeError):
    """Raised after a failed model execution has been recorded safely."""


class ConversationNotFoundError(RuntimeError):
    """Raised when a supplied thread ID has no matching conversation."""


@dataclass(frozen=True)
class AgentTurnResult:
    """Public result of one completed agent turn."""

    conversation_id: int
    thread_id: str
    response: str
    provider: str
    model: str


class ConversationAgentService:
    """Create or continue one conversation and save each completed turn."""

    def __init__(
        self,
        *,
        graph: AgentGraph,
        provider: str,
        model_name: str,
        booking_conversation: BookingConversationService | None = None,
        cancellation_conversation: CancellationConversationService | None = None,
        knowledge_service: KnowledgeService | None = None,
        handoff_service: HumanHandoffService | None = None,
        reschedule_conversation: RescheduleConversationService | None = None,
        outcome_service: ConversationOutcomeService | None = None,
    ) -> None:
        self._graph = graph
        self._provider = provider
        self._model_name = model_name
        self._booking_conversation = booking_conversation
        self._cancellation_conversation = cancellation_conversation
        self._knowledge_service = knowledge_service
        self._handoff_service = handoff_service
        self._reschedule_conversation = reschedule_conversation
        self._outcome_service = outcome_service

    @staticmethod
    def _resolve_conversation(
        session: Session,
        thread_id: str | None,
    ) -> AIConversation:
        """Create a conversation or load the one identified by a thread ID."""

        if thread_id is None:
            conversation = AIConversation(
                id=ConversationAgentService._sqlite_next_id(session, AIConversation),
                thread_id=str(uuid4()),
                status="active",
            )
            session.add(conversation)
            session.flush()
            return conversation

        conversation = session.scalar(
            select(AIConversation).where(AIConversation.thread_id == thread_id)
        )
        if conversation is None:
            raise ConversationNotFoundError("Conversation thread was not found.")
        return conversation

    @staticmethod
    def _load_history(
        session: Session,
        conversation_id: int,
    ) -> list[HistoryMessage]:
        """Load persisted user and assistant messages in stable insertion order."""

        messages = session.scalars(
            select(AIMessage)
            .where(
                AIMessage.conversation_id == conversation_id,
                AIMessage.role.in_(("user", "assistant")),
            )
            .order_by(AIMessage.id)
        ).all()
        return [
            HistoryMessage(role=message.role, content=message.content)
            for message in messages
            if message.role in {"user", "assistant"}
        ]

    @staticmethod
    def _explicit_operation_intent(message: str) -> str | None:
        normalized = " ".join(message.casefold().split())
        normalized = re.sub(r"\b(?:canel|cancell|cancelll)\b", "cancel", normalized)
        normalized = re.sub(
            r"\b(?:reschdeule|reschdule|rescedule|reshedule|resheddule)\b",
            "reschedule",
            normalized,
        )
        normalized = re.sub(r"\b(?:bok|boook|boking)\b", "booking", normalized)
        if (
            re.search(r"\b(cancel|cancellation)\b.*\bappointment\b", normalized)
            or re.search(r"\bappointment\b.*\b(cancel|cancellation)\b", normalized)
            or re.search(r"\b(cancel|cancellation)\b.*\bbooking\b", normalized)
            or re.search(
                r"\b(cancel|cancellation)\b\s+(?:option\s+)?\d{1,2}\b",
                normalized,
            )
            or re.search(
                r"\b(cancel|cancellation)\b.*\b(first|second|third|this)\b",
                normalized,
            )
            or re.search(r"\bi\s+need\s+to\s+cancel\b", normalized)
            or normalized == "cancel appointment"
        ):
            return "CANCEL"
        if re.search(r"\b(reschedule|rescheduling)\b", normalized) or re.search(
            r"\bmove\b.*\bappointment\b", normalized
        ):
            return "RESCHEDULE"
        if (
            re.search(r"\b(book|booking|schedule|make)\b.*\bappointment\b", normalized)
            or re.search(r"\bappointment\b.*\b(book|booking|schedule)\b", normalized)
        ):
            return "BOOK"
        return None

    @staticmethod
    def _explicit_operation_intents(message: str) -> set[str]:
        normalized = " ".join(message.casefold().split())
        normalized = re.sub(r"\b(?:canel|cancell|cancelll)\b", "cancel", normalized)
        normalized = re.sub(
            r"\b(?:reschdeule|reschdule|rescedule|reshedule|resheddule)\b",
            "reschedule",
            normalized,
        )
        normalized = re.sub(r"\b(?:bok|boook|boking)\b", "booking", normalized)
        intents: set[str] = set()
        if (
            re.search(r"\b(cancel|cancellation)\b.*\bappointment\b", normalized)
            or re.search(r"\bappointment\b.*\b(cancel|cancellation)\b", normalized)
            or re.search(r"\b(cancel|cancellation)\b.*\bbooking\b", normalized)
            or re.search(
                r"\b(cancel|cancellation)\b\s+(?:option\s+)?\d{1,2}\b",
                normalized,
            )
            or re.search(
                r"\b(cancel|cancellation)\b.*\b(first|second|third|this)\b",
                normalized,
            )
            or re.search(r"\bi\s+need\s+to\s+cancel\b", normalized)
            or re.search(r"\bcancel\b\s+apt-", normalized)
        ):
            intents.add("CANCEL")
        if re.search(r"\b(reschedule|rescheduling)\b", normalized) or re.search(
            r"\bmove\b.*(?:\bappointment\b|\bapt-)", normalized
        ):
            intents.add("RESCHEDULE")
        if (
            re.search(r"\b(book|booking|schedule|make)\b.*\bappointment\b", normalized)
            or re.search(r"\bappointment\b.*\b(book|booking|schedule)\b", normalized)
            or re.search(r"\bbook\s+(?:another|new)\b", normalized)
        ):
            intents.add("BOOK")
        return intents

    @staticmethod
    def _short_greeting_response(message: str) -> str | None:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        if normalized in {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}:
            return "Hello! How can I help you today?"
        return None

    @staticmethod
    def _neutral_acknowledgement_response(message: str) -> str | None:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        if normalized in {"ok", "okay", "alright", "got it", "cool", "thanks", "thank you"}:
            return "You're welcome. I can help with services, availability, booking, viewing, cancellation, or rescheduling."
        return None

    @staticmethod
    def _out_of_scope_response(message: str) -> str | None:
        boundary = appointment_scope_boundary_response(message)
        if boundary is not None:
            return (
                "I'm here to help with appointments, services and availability. "
                "I can help you book, view, cancel or reschedule an appointment."
            )
        normalized = " ".join(message.casefold().strip(" .!?").split())
        if re.search(
            r"\b(policy|policies|preparation|prepare|bring|documents?|faq|"
            r"terms|refund|pricing|price)\b",
            normalized,
        ) and not re.search(r"\b(services?|availability|appointment|book|cancel|reschedule|view)\b", normalized):
            return (
                "I don't have verified information for that yet. I can help with "
                "services, availability, booking, viewing appointments, "
                "cancellation, and rescheduling."
            )
        return None

    @staticmethod
    def _reminder_capability_response(message: str) -> str | None:
        normalized = " ".join(message.casefold().strip(" .!?").split())
        normalized = re.sub(r"\bremainders?\b", "reminders", normalized)
        if not re.search(r"\b(reminder|reminders|remind)\b", normalized):
            return None
        if not re.search(
            r"\b(before|prior|ahead|appointment|appointments|schedule|scheduled)\b",
            normalized,
        ):
            return None
        return (
            "Yes. Confirmed future appointments can have durable appointment "
            "reminders. The system stores reminder records, processes due "
            "reminders through the reminder service, and supports manual or "
            "scheduled trigger commands for the demo environment."
        )

    @staticmethod
    def _active_workflow_out_of_scope_response(
        message: str,
        snapshot_values: dict[str, object],
    ) -> str | None:
        if appointment_scope_boundary_response(message) is None:
            return None
        booking = BookingFlowState.model_validate(
            snapshot_values.get("booking_flow") or {}
        )
        if booking.active:
            progress = "Your booking is still in progress"
            if booking.service_name:
                progress = f"Your {booking.service_name} booking is still in progress"
            return (
                "I'm focused on appointment-related help, so I can't help with that. "
                f"{progress} whenever you're ready to continue."
            )
        cancellation = CancellationFlowState.model_validate(
            snapshot_values.get("cancellation_flow") or {}
        )
        if cancellation.active:
            return (
                "I'm focused on appointment-related help, so I can't help with that. "
                "Your cancellation request is still in progress whenever you're ready to continue."
            )
        reschedule = RescheduleFlowState.model_validate(
            snapshot_values.get("reschedule_flow") or {}
        )
        if reschedule.active:
            return (
                "I'm focused on appointment-related help, so I can't help with that. "
                "Your reschedule request is still in progress whenever you're ready to continue."
            )
        return None

    @staticmethod
    def _conflicting_mutation_response(message: str) -> str | None:
        intents = ConversationAgentService._explicit_operation_intents(message)
        if len(intents) < 2:
            return None
        labels = {
            "BOOK": "creating a new booking",
            "CANCEL": "cancelling the existing appointment",
            "RESCHEDULE": "rescheduling the existing appointment",
        }
        ordered = [
            labels[intent]
            for intent in ("CANCEL", "RESCHEDULE", "BOOK")
            if intent in intents
        ]
        if len(ordered) == 2:
            choices = f"{ordered[0]} or {ordered[1]}"
        else:
            choices = ", ".join(ordered[:-1]) + f", or {ordered[-1]}"
        return (
            "I can help with those appointment changes, but I should handle "
            f"one controlled action at a time. Which would you like to do first: {choices}?"
        )

    @staticmethod
    def _human_handoff_response(message: str) -> str | None:
        if not HumanHandoffService.is_explicit_request(message):
            return None
        return (
            "I can't transfer you to a person from this demo chat yet. "
            "I can request assistance from a member of the team, but I can't "
            "promise an immediate live transfer."
        )

    def _durable_human_handoff_response(
        self,
        *,
        session: Session,
        conversation: AIConversation,
        message: str,
    ) -> str | None:
        if not HumanHandoffService.is_explicit_request(message):
            return None
        if self._handoff_service is None:
            return (
                "I can't transfer you to a person from this demo chat yet. "
                "I can keep helping here with services, availability, booking, "
                "cancellation, or rescheduling."
            )
        result = self._handoff_service.request_handoff(
            session=session,
            conversation_id=conversation.id,
            thread_id=conversation.thread_id,
            channel="CHAT",
            reason="CUSTOMER_REQUESTED_HUMAN",
            context_summary=message,
        )
        if self._outcome_service is not None:
            self._outcome_service.record_outcome(
                session,
                thread_id=conversation.thread_id,
                outcome_type="HANDOFF_REQUESTED",
                status="SUCCESS",
                summary="Customer requested human assistance.",
                handoff_id=result.handoff.id,
                idempotency_key=f"outcome_handoff_{result.handoff.id}_{conversation.thread_id}",
            )
        prefix = (
            "I've requested assistance from a member of the team."
            if result.created
            else "Your request for human assistance is already in the queue."
        )
        return (
            f"{prefix} I can't promise an immediate live transfer here, "
            "but the request is now available for an operator to review."
        )

    def _knowledge_response(
        self,
        *,
        session: Session,
        message: str,
        snapshot_values: dict[str, object] | None = None,
    ) -> str | None:
        if self._knowledge_service is None:
            return None
        if not self._knowledge_service.should_answer(message):
            return None
        answer = self._customer_knowledge_answer(
            self._knowledge_service.answer(
                session=session,
                question=message,
            ).answer
        )
        pending_prompt = self._pending_workflow_prompt(snapshot_values or {})
        if pending_prompt is None:
            return answer
        return f"{answer}\n\n{pending_prompt}"

    @staticmethod
    def _customer_knowledge_answer(answer: str) -> str:
        """Remove retrieval/debug wording from ordinary customer chat answers."""

        lines = [
            line
            for line in answer.splitlines()
            if not line.strip().casefold().startswith(("source:", "sources:"))
        ]
        natural = "\n".join(lines).strip()
        natural = re.sub(
            r"\bDemonstration knowledge:\s*",
            "",
            natural,
            flags=re.IGNORECASE,
        ).strip()
        return natural[:1].upper() + natural[1:] if natural else answer

    @staticmethod
    def _pending_workflow_prompt(snapshot_values: dict[str, object]) -> str | None:
        booking_flow = snapshot_values.get("booking_flow")
        if isinstance(booking_flow, dict) and booking_flow.get("active"):
            service_name = booking_flow.get("service_name")
            if booking_flow.get("service_id") is None:
                return "Which service would you like to book?"
            if booking_flow.get("date_preference") is None:
                service_text = f" for {service_name}" if service_name else ""
                return f"What date would you prefer{service_text}?"
            if booking_flow.get("time_preference") is None or not booking_flow.get(
                "displayed_options"
            ):
                return "Do you prefer morning, afternoon, evening, or any available time?"
            if booking_flow.get("selected_slot") is None:
                return "Please choose one of the displayed appointment options."
            if booking_flow.get("customer_name") is None:
                return "What name should I use for this appointment?"
            if booking_flow.get("customer_phone") is None:
                return "What phone number should I use for the booking?"
            if booking_flow.get("confirmation_state") == "pending_confirmation":
                return (
                    "Please say 'confirm booking' if you would like me to create "
                    "this appointment, or tell me what you would like to change."
                )
        return None

    @staticmethod
    def _completed_followup_response(
        message: str,
        last_result: object,
    ) -> str | None:
        if not isinstance(last_result, dict):
            return None
        operation = last_result.get("operation_type")
        normalized = " ".join(message.casefold().strip(" .!?").split())
        if operation == "BOOK" and re.search(
            r"\b(did it go through|did you book|what did i just book|"
            r"what is the reference|what time is it|is it booked|"
            r"was my appointment created)\b",
            normalized,
        ):
            reference = last_result.get("appointment_reference")
            return f"Yes. Your appointment is confirmed. Reference: {reference}."
        if operation == "CANCEL" and re.search(
            r"\b(is it cancelled|did you cancel|cancelled now|"
            r"is that appointment gone|what happened to it)\b",
            normalized,
        ):
            reference = last_result.get("appointment_reference")
            return f"Yes. Appointment {reference} is cancelled."
        if operation == "RESCHEDULE" and re.search(
            r"\b(did you reschedule|what time is it now|"
            r"what is the new reference|did it move|new appointment confirmed)\b",
            normalized,
        ):
            reference = last_result.get("replacement_reference")
            starts_at = last_result.get("starts_at")
            schedule = ""
            if isinstance(starts_at, str):
                try:
                    parsed_start = datetime.fromisoformat(starts_at)
                except ValueError:
                    schedule = f" New time: {starts_at}."
                else:
                    schedule = (
                        " New time: "
                        f"{friendly_date(parsed_start)} at {friendly_time(parsed_start)}."
                    )
            return (
                "Yes. Your appointment was rescheduled. "
                f"New reference: {reference}.{schedule}"
            )
        return None

    @staticmethod
    def _empty_mutation_state(intent: str) -> dict[str, object]:
        updates: dict[str, object] = {
            "pending_booking_proposal": None,
            "pending_cancellation_proposal": None,
            "pending_reschedule_proposal": None,
        }
        if intent != "BOOK":
            updates["booking_flow"] = BookingFlowState.new_conversation().model_dump(
                mode="json"
            )
            updates["booking_discovery"] = None
        if intent != "CANCEL":
            updates["cancellation_flow"] = (
                CancellationFlowState.new_conversation().model_dump(mode="json")
            )
        if intent != "RESCHEDULE":
            updates["reschedule_flow"] = (
                RescheduleFlowState.new_conversation().model_dump(mode="json")
            )
        return updates

    @staticmethod
    def _clear_all_mutation_state() -> dict[str, object]:
        """Return a graph update that removes all active mutation state."""

        return {
            "pending_booking_proposal": None,
            "pending_cancellation_proposal": None,
            "pending_reschedule_proposal": None,
            "booking_flow": BookingFlowState.new_conversation().model_dump(
                mode="json"
            ),
            "booking_discovery": None,
            "cancellation_flow": CancellationFlowState.new_conversation().model_dump(
                mode="json"
            ),
            "reschedule_flow": RescheduleFlowState.new_conversation().model_dump(
                mode="json"
            ),
        }

    @staticmethod
    def _explicit_operation_intent(normalized_message: str) -> str | None:
        """Return the explicit controlled operation requested by the user."""

        if re.search(r"\bapt-[a-z0-9]{4,28}\b", normalized_message) and re.search(
            r"\b(status|confirmed|confirm|active|scheduled|check|whether)\b",
            normalized_message,
        ):
            return "VIEW"
        if re.search(
            r"\b(view|show|see|list|check|find)\b.*\b(my\s+)?appointments?\b",
            normalized_message,
        ):
            return "VIEW"
        if re.search(r"\b(cancel|cancellation)\b", normalized_message):
            return "CANCEL"
        if re.search(
            r"\b(reschedule|rescheduling|move)\b",
            normalized_message,
        ) or re.search(r"\bchange\b.*\bappointment\b", normalized_message):
            return "RESCHEDULE"
        if re.search(
            r"\b(book|booking|schedule|make)\b.*\bappointments?\b",
            normalized_message,
        ):
            return "BOOK"
        return None

    @staticmethod
    def _is_abandon_intent(message: str) -> bool:
        normalized = " ".join(
            message.casefold().replace("don't", "dont").strip(" .!?").split()
        )
        return normalized in {
            "never mind",
            "nevermind",
            "stop",
            "forget it",
            "leave it",
            "dont do that",
            "do not do that",
        }

    @staticmethod
    def _is_appointment_recall_question(message: str) -> bool:
        """True for a retrospective question about an appointment already
        acted on in this conversation - never a request to book/change one."""

        return bool(_APPOINTMENT_RECALL_PATTERN.search(message))

    def _appointment_recall_response(
        self,
        *,
        session: Session,
        thread_id: str,
    ) -> str:
        """Ground a retrospective appointment question in the SAME thread's
        actual persisted booking outcome - never in the model's own
        freeform memory, and never in any other thread's data."""

        no_booking_response = (
            "I don't have a booking recorded in this conversation yet. "
            "Would you like to check availability or book an appointment?"
        )
        if self._outcome_service is None:
            return no_booking_response
        info = self._outcome_service.get_current_appointment_for_thread(
            session, thread_id=thread_id
        )
        if info is None:
            return no_booking_response
        if info.status == "CANCELLED":
            return (
                f"The appointment from this conversation, {info.reference} for "
                f"{info.service_name} on {friendly_date(info.start_time)}, was "
                "cancelled. Would you like to book a new one?"
            )
        location_line = f"Location: {info.location_name}\n" if info.location_name else ""
        return (
            "Here are the details from this conversation:\n"
            f"Reference: {info.reference}\n"
            f"Service: {info.service_name}\n"
            f"Staff: {info.staff_name}\n"
            f"Date: {friendly_date(info.start_time)}\n"
            f"Time: {friendly_time_range(info.start_time, info.end_time)}\n"
            f"{location_line}"
        ).strip()

    @staticmethod
    def _booking_correction_kind(message: str) -> str | None:
        normalized = " ".join(
            message.casefold().replace("don't", "dont").strip(" .!?").split()
        )
        normalized = re.sub(r"\b(?:chnage|chagne|chaneg)\b", "change", normalized)
        wants_phone = bool(
            re.search(
                r"\b(phone|number|contact|contact number|mobile)\b.*\b(wrong|change|update|correct)\b",
                normalized,
            )
            or re.search(
                r"\b(change|update|correct)\b.*\b(phone|number|contact|contact number|mobile)\b",
                normalized,
            )
            # Relative digit correction ("change the last digit to 8",
            # "last two digits to 89") never mentions phone/number/contact.
            or re.search(r"\blast\s+(?:\w+\s+)?digits?\b[^\d]*?\bto\s+\d+\b", normalized)
            # Full replacement expressed without a phone-specific keyword
            # ("Actually use 0779876543.", "No, that's wrong, 0712345678").
            or (
                re.search(
                    r"\b(wrong|incorrect|mistake|typo|actually|instead|correct|sorry)\b",
                    normalized,
                )
                and re.search(
                    r"(?<![A-Za-z0-9-])(?:\+|00)?\d[\d\s().-]{5,}\d(?![A-Za-z0-9-])",
                    message,
                )
            )
        )
        wants_name = bool(
            re.search(r"\b(use|change|update|correct)\b.*\bname\b", normalized)
            or re.search(r"\bname\b.*\b(wrong|change|update|correct)\b", normalized)
            or (normalized.startswith("use ") and normalized.endswith(" instead"))
        )
        if wants_phone and wants_name:
            return "BOTH"
        if wants_phone:
            return "PHONE"
        if wants_name:
            return "NAME"
        return None

    def _handle_pending_booking_correction(
        self,
        *,
        session: Session,
        thread_id: str,
        user_message: str,
        graph_config: dict[str, object],
        history: list[HistoryMessage],
        booking_flow: object,
        pending_proposal: object,
    ) -> dict[str, object] | None:
        """Handle deterministic customer corrections during booking HITL."""

        if self._booking_conversation is None or not isinstance(
            pending_proposal, dict
        ):
            return None
        correction_kind = self._booking_correction_kind(user_message)
        if correction_kind is None:
            return None

        proposal_id = pending_proposal.get("proposal_id")
        self._graph.invoke(
            Command(
                resume={
                    "decision": "REJECT",
                    "proposal_id": proposal_id,
                }
            ),
            config=graph_config,
        )
        corrected = BookingFlowState.model_validate(booking_flow or {})
        # A relative digit correction ("change the last digit to 8") needs
        # the previously-collected phone as its base - wiping it here (as
        # done below for a full replacement) would destroy the value it
        # needs to correct against, so it is deliberately preserved and left
        # for the phone-correction handling inside BookingConversationService
        # to resolve against the still-present original value.
        relative_phone_resolvable = correction_kind in {
            "PHONE",
            "BOTH",
        } and apply_relative_phone_digit_correction(
            user_message, corrected.customer_phone
        ) is not None
        updates: dict[str, object] = {
            "proposal": None,
            "confirmation_state": None,
        }
        if correction_kind in {"PHONE", "BOTH"} and not relative_phone_resolvable:
            updates["customer_phone"] = None
        if correction_kind in {"NAME", "BOTH"}:
            updates["customer_name"] = None
            updates["identity_name_conflict"] = False
        corrected = corrected.model_copy(update=updates, deep=True)

        has_phone_text = relative_phone_resolvable or bool(
            re.search(
                r"(?<![A-Za-z0-9-])(?:\+|00)?\d[\d\s().-]{5,}\d(?![A-Za-z0-9-])",
                user_message,
            )
        )
        has_name_text = bool(
            re.search(
                r"\b(?:use|name is|i am|i'm)\b\s+[A-Za-z][A-Za-z .'-]+",
                user_message,
                flags=re.IGNORECASE,
            )
        )
        should_collect_now = (
            correction_kind == "PHONE"
            and has_phone_text
            or correction_kind == "NAME"
            and has_name_text
            or correction_kind == "BOTH"
            and has_phone_text
            and has_name_text
        )
        graph_input: dict[str, object] = {
            "history": history,
            "user_message": user_message,
            "include_introduction": False,
        }
        graph_input.update(self._empty_mutation_state("BOOK"))
        if should_collect_now:
            booking_turn = self._booking_conversation.process(
                session=session,
                thread_id=thread_id,
                user_message=user_message,
                current_state=corrected,
            )
            if booking_turn is not None:
                graph_input.update(
                    {
                        "booking_flow": booking_turn.booking_flow.model_dump(
                            mode="json"
                        ),
                        "application_response": booking_turn.response,
                        "pending_booking_proposal": (
                            booking_turn.pending_proposal.model_dump(mode="json")
                            if booking_turn.pending_proposal is not None
                            else None
                        ),
                        "booking_events": [],
                    }
                )
                return self._graph.invoke(graph_input, config=graph_config)

        graph_input.update(
            {
                "booking_flow": corrected.model_dump(mode="json"),
                "application_response": (
                    "What phone number should I use for the booking?"
                    if correction_kind == "PHONE"
                    else "What name and phone number should I use for this appointment?"
                    if correction_kind == "BOTH"
                    else "What name should I use for this appointment?"
                ),
                "pending_booking_proposal": None,
                "booking_events": [],
            }
        )
        return self._graph.invoke(graph_input, config=graph_config)

    def respond(
        self,
        user_message: str,
        session: Session,
        thread_id: str | None = None,
    ) -> AgentTurnResult:
        """Execute one model call while creating or continuing a conversation."""

        conversation = self._resolve_conversation(session, thread_id)
        history = self._load_history(session, conversation.id)
        include_introduction = not any(
            message["role"] == "assistant" for message in history
        )
        conversation.status = "active"

        graph_config = {
            "configurable": {
                "thread_id": str(conversation.thread_id),
            }
        }
        session.add(
            AIMessage(
                id=self._sqlite_next_id(session, AIMessage),
                conversation_id=conversation.id,
                role="user",
                content=user_message,
            )
        )
        event = AIEvent(
            id=self._sqlite_next_id(session, AIEvent),
            conversation_id=conversation.id,
            event_type="model_call",
            node_name="respond_with_history",
            model_name=self._model_name,
            status="pending",
        )
        session.add(event)

        logger.info(
            "agent_turn_started thread_id=%s provider=%s model=%s",
            conversation.thread_id,
            self._provider,
            self._model_name,
        )

        try:
            get_state = getattr(self._graph, "get_state", None)
            snapshot = get_state(graph_config) if callable(get_state) else None
            snapshot_values = getattr(snapshot, "values", {}) or {}
            snapshot_tasks = getattr(snapshot, "tasks", ()) or ()
            has_pending_interrupt = any(
                getattr(task, "interrupts", ()) for task in snapshot_tasks
            )
            pending_proposal = snapshot_values.get("pending_booking_proposal")
            pending_cancellation = snapshot_values.get(
                "pending_cancellation_proposal"
            )
            pending_reschedule = snapshot_values.get(
                "pending_reschedule_proposal"
            )
            switch_intent = self._explicit_operation_intent(user_message)
            active_interrupt_intent = (
                "RESCHEDULE"
                if has_pending_interrupt and pending_reschedule is not None
                else "CANCEL"
                if has_pending_interrupt and pending_cancellation is not None
                else "BOOK"
                if has_pending_interrupt and pending_proposal is not None
                else None
            )
            prehandled_graph_output = (
                {
                    "response": self._appointment_recall_response(
                        session=session,
                        thread_id=str(conversation.thread_id),
                    )
                }
                if not has_pending_interrupt
                and self._is_appointment_recall_question(user_message)
                else None
            )
            if prehandled_graph_output is None:
                prehandled_graph_output = (
                    self._handle_pending_booking_correction(
                        session=session,
                        thread_id=str(conversation.thread_id),
                        user_message=user_message,
                        graph_config=graph_config,
                        history=history,
                        booking_flow=snapshot_values.get("booking_flow"),
                        pending_proposal=pending_proposal,
                    )
                    if has_pending_interrupt and pending_proposal is not None
                    else None
                )
            if (
                prehandled_graph_output is None
                and
                has_pending_interrupt
                and switch_intent is not None
                and active_interrupt_intent is not None
                and switch_intent != active_interrupt_intent
            ):
                proposal = (
                    pending_reschedule
                    if active_interrupt_intent == "RESCHEDULE"
                    else pending_cancellation
                    if active_interrupt_intent == "CANCEL"
                    else pending_proposal
                )
                proposal_id = (
                    proposal.get("proposal_id") if isinstance(proposal, dict) else None
                )
                self._graph.invoke(
                    Command(
                        resume={
                            "decision": "REJECT",
                            "proposal_id": proposal_id,
                        }
                    ),
                    config=graph_config,
                )
                snapshot = get_state(graph_config) if callable(get_state) else None
                snapshot_values = getattr(snapshot, "values", {}) or {}
                snapshot_tasks = getattr(snapshot, "tasks", ()) or ()
                has_pending_interrupt = any(
                    getattr(task, "interrupts", ()) for task in snapshot_tasks
                )
                pending_proposal = snapshot_values.get("pending_booking_proposal")
                pending_cancellation = snapshot_values.get(
                    "pending_cancellation_proposal"
                )
                pending_reschedule = snapshot_values.get(
                    "pending_reschedule_proposal"
                )
            if has_pending_interrupt and pending_reschedule is not None:
                event.event_type = "reschedule_confirmation_resume"
                event.node_name = "await_reschedule_confirmation"
            elif has_pending_interrupt and pending_cancellation is not None:
                event.event_type = "cancellation_confirmation_resume"
                event.node_name = "await_cancellation_confirmation"
            elif has_pending_interrupt:
                event.event_type = "booking_confirmation_resume"
                event.node_name = "await_booking_confirmation"
            if prehandled_graph_output is not None:
                graph_output = prehandled_graph_output
            elif has_pending_interrupt and pending_reschedule is not None:
                reschedule_flow = snapshot_values.get("reschedule_flow")
                decision = decide_reschedule_with_context(
                    user_message,
                    reschedule_flow,
                    pending_reschedule,
                )
                if decision == "AMBIGUOUS":
                    graph_output = {
                        "response": (
                            "Please say 'yes' or 'confirm reschedule' to "
                            "reschedule this appointment, or say 'no' to keep it."
                        ),
                        "reschedule_events": [],
                    }
                else:
                    proposal_id = (
                        pending_reschedule.get("proposal_id")
                        if isinstance(pending_reschedule, dict)
                        else None
                    )
                    graph_output = self._graph.invoke(
                        Command(
                            resume={
                                "decision": decision,
                                "proposal_id": proposal_id,
                            }
                        ),
                        config=graph_config,
                    )
            elif has_pending_interrupt and pending_cancellation is not None:
                cancellation_flow = snapshot_values.get("cancellation_flow")
                decision = decide_cancellation_with_context(
                    user_message,
                    cancellation_flow,
                    pending_cancellation,
                )
                if decision == "AMBIGUOUS":
                    graph_output = {
                        "response": (
                            "Please say 'yes' or 'confirm cancellation' to cancel "
                            "this appointment, or say 'no' to keep it."
                        ),
                        "cancellation_events": [],
                    }
                else:
                    proposal_id = (
                        pending_cancellation.get("proposal_id")
                        if isinstance(pending_cancellation, dict)
                        else None
                    )
                    graph_output = self._graph.invoke(
                        Command(
                            resume={
                                "decision": decision,
                                "proposal_id": proposal_id,
                            }
                        ),
                        config=graph_config,
                    )
            elif has_pending_interrupt:
                # When the graph is awaiting booking confirmation, we only
                # accept short natural affirmatives ("yes", "yeah") if the
                # booking flow explicitly references the same pending
                # proposal and is in `pending_confirmation` state. Otherwise
                # defer to the conservative parser.
                booking_flow = snapshot_values.get("booking_flow")
                pending_proposal_obj = snapshot_values.get("pending_booking_proposal")
                decision = decide_confirmation_with_context(
                    user_message, booking_flow, pending_proposal_obj
                )
                if decision == "AMBIGUOUS":
                    graph_output = {
                        "response": (
                            "Say yes if you would like me to confirm this "
                            "appointment, or tell me what you would like to change."
                        ),
                        "booking_events": [],
                    }
                else:
                    proposal_id = (
                        pending_proposal.get("proposal_id")
                        if isinstance(pending_proposal, dict)
                        else None
                    )
                    graph_output = self._graph.invoke(
                        Command(
                            resume={
                                "decision": decision,
                                "proposal_id": proposal_id,
                            }
                        ),
                        config=graph_config,
                    )
            else:
                followup_response = self._completed_followup_response(
                    user_message,
                    snapshot_values.get("last_operation_result"),
                )
                knowledge_response = self._knowledge_response(
                    session=session,
                    message=user_message,
                    snapshot_values=snapshot_values,
                )
                deterministic_response = (
                    self._conflicting_mutation_response(user_message)
                    or self._durable_human_handoff_response(
                        session=session,
                        conversation=conversation,
                        message=user_message,
                    )
                    or (
                        self._short_greeting_response(user_message)
                        if not include_introduction
                        else None
                    )
                    or self._neutral_acknowledgement_response(user_message)
                    or self._reminder_capability_response(user_message)
                    or self._active_workflow_out_of_scope_response(
                        user_message,
                        snapshot_values,
                    )
                    or knowledge_response
                    or self._out_of_scope_response(user_message)
                )
                graph_input: dict[str, object] = {
                    "history": history,
                    "user_message": user_message,
                    "include_introduction": include_introduction,
                }
                if followup_response is not None or deterministic_response is not None:
                    graph_input.update(
                        {
                            "application_response": (
                                followup_response or deterministic_response
                            ),
                            "booking_events": [],
                            "cancellation_events": [],
                            "reschedule_events": [],
                        }
                    )
                    graph_output = self._graph.invoke(
                        graph_input,
                        config=graph_config,
                    )
                else:
                    view_flow = snapshot_values.get("view_appointments_flow")
                    view_candidates = (
                        view_flow.get("displayed_appointment_candidates")
                        if isinstance(view_flow, dict)
                        else None
                    )
                    view_phone = (
                        view_flow.get("normalized_phone")
                        if isinstance(view_flow, dict)
                        else None
                    )
                    normalized_message = " ".join(user_message.casefold().split())
                    normalized_message = re.sub(
                        r"\b(?:reschdeule|reschdule|rescedule|reshedule|resheddule)\b",
                        "reschedule",
                        normalized_message,
                    )
                    normalized_message = re.sub(
                        r"\b(?:canel|cancell|cancelll)\b",
                        "cancel",
                        normalized_message,
                    )
                    explicit_operation = self._explicit_operation_intent(
                        normalized_message
                    )
                    view_operation_requested = bool(
                        view_candidates
                        and view_phone
                        and (
                            re.search(
                                r"\b(cancel|cancellation|reschedule|rescheduling|move)\b",
                                normalized_message,
                            )
                            or re.search(
                                r"\bchange\b.*\bappointment\b",
                                normalized_message,
                            )
                        )
                    )
                    active_cancellation_state = snapshot_values.get("cancellation_flow")
                    cancellation_is_active = (
                        isinstance(active_cancellation_state, dict)
                        and bool(active_cancellation_state.get("active"))
                    )
                    active_reschedule_state = snapshot_values.get("reschedule_flow")
                    reschedule_is_active = (
                        isinstance(active_reschedule_state, dict)
                        and bool(active_reschedule_state.get("active"))
                    )
                    reschedule_verified_cancel_state: dict[str, object] | None = None
                    if explicit_operation == "CANCEL" and isinstance(
                        active_reschedule_state,
                        dict,
                    ):
                        reschedule_state = RescheduleFlowState.model_validate(
                            active_reschedule_state
                        )
                        if (
                            reschedule_state.active
                            and reschedule_state.verified_appointment is not None
                        ):
                            appointment = reschedule_state.verified_appointment
                            reschedule_verified_cancel_state = CancellationFlowState(
                                active=True,
                                appointment_reference=appointment.appointment_reference,
                                normalized_phone=appointment.normalized_phone,
                                verified_appointment=appointment,
                            ).model_dump(mode="json")
                    view_reschedule_state = (
                        {
                            "active": True,
                            "normalized_phone": view_phone,
                            "displayed_appointment_candidates": view_candidates,
                        }
                        if view_candidates
                        and view_phone
                        and (
                            re.search(r"\b(reschedule|rescheduling|move)\b", normalized_message)
                            or re.search(
                                r"\bchange\b.*\bappointment\b",
                                normalized_message,
                            )
                        )
                        else (
                            None
                            if explicit_operation == "RESCHEDULE"
                            and not reschedule_is_active
                            else snapshot_values.get("reschedule_flow")
                        )
                    )
                    view_cancellation_state = (
                        reschedule_verified_cancel_state
                        if reschedule_verified_cancel_state is not None
                        else
                        {
                            "active": True,
                            "normalized_phone": view_phone,
                            "displayed_appointment_candidates": view_candidates,
                        }
                        if view_candidates
                        and view_phone
                        and re.search(r"\b(cancel|cancellation)\b", normalized_message)
                        else (
                            None
                            if explicit_operation == "CANCEL"
                            else snapshot_values.get("cancellation_flow")
                        )
                    )
                    view_appointments_turn = (
                        self._cancellation_conversation.process_view_appointments(
                            session=session,
                            user_message=user_message,
                            current_state=(
                                None
                                if explicit_operation == "VIEW"
                                else snapshot_values.get("view_appointments_flow")
                            ),
                        )
                        if self._cancellation_conversation is not None
                        and not view_operation_requested
                        and (
                            not cancellation_is_active
                            or explicit_operation == "VIEW"
                        )
                        else None
                    )
                    cancellation_turn = (
                        self._cancellation_conversation.process(
                            session=session,
                            thread_id=str(conversation.thread_id),
                            user_message=user_message,
                            current_state=view_cancellation_state,
                        )
                        if self._cancellation_conversation is not None
                        and view_appointments_turn is None
                        and explicit_operation != "RESCHEDULE"
                        and (
                            cancellation_is_active
                            or re.search(
                                r"\b(cancel|cancellation)\b",
                                normalized_message,
                            )
                        )
                        else None
                    )
                    reschedule_turn = (
                        self._reschedule_conversation.process(
                            session=session,
                            thread_id=str(conversation.thread_id),
                            user_message=user_message,
                            current_state=view_reschedule_state,
                        )
                        if self._reschedule_conversation is not None
                        and cancellation_turn is None
                        and view_appointments_turn is None
                        and explicit_operation != "CANCEL"
                        else None
                    )
                    booking_turn = (
                        self._booking_conversation.process(
                            session=session,
                            thread_id=str(conversation.thread_id),
                            user_message=user_message,
                            current_state=snapshot_values.get("booking_flow"),
                            discovery_state=snapshot_values.get(
                                "booking_discovery"
                            ),
                        )
                        if self._booking_conversation is not None
                        and cancellation_turn is None
                        and reschedule_turn is None
                        and view_appointments_turn is None
                        else None
                    )
                    if view_appointments_turn is not None:
                        graph_input.update(self._clear_all_mutation_state())
                        graph_input.update(
                            {
                                "view_appointments_flow": (
                                    view_appointments_turn.view_appointments_flow
                                ),
                                "application_response": view_appointments_turn.response or None,
                                "booking_events": [],
                                "cancellation_events": [],
                                "reschedule_events": [],
                            }
                        )
                    elif reschedule_turn is not None:
                        graph_input.update(
                            self._empty_mutation_state("RESCHEDULE")
                        )
                        graph_input["view_appointments_flow"] = None
                        graph_input.update(
                            {
                                "reschedule_flow": (
                                    reschedule_turn.reschedule_flow.model_dump(
                                        mode="json"
                                    )
                                ),
                                "application_response": reschedule_turn.response or None,
                                "pending_reschedule_proposal": (
                                    reschedule_turn.pending_proposal.model_dump(
                                        mode="json"
                                    )
                                    if reschedule_turn.pending_proposal is not None
                                    else None
                                ),
                            }
                        )
                    elif cancellation_turn is not None:
                        graph_input.update(self._empty_mutation_state("CANCEL"))
                        graph_input["view_appointments_flow"] = None
                        graph_input.update(
                            {
                                "cancellation_flow": (
                                    cancellation_turn.cancellation_flow.model_dump(
                                        mode="json"
                                    )
                                ),
                                "application_response": cancellation_turn.response or None,
                                "pending_cancellation_proposal": (
                                    cancellation_turn.pending_proposal.model_dump(
                                        mode="json"
                                    )
                                    if cancellation_turn.pending_proposal is not None
                                    else None
                                ),
                            }
                        )
                    elif booking_turn is not None:
                        graph_input.update(self._empty_mutation_state("BOOK"))
                        graph_input["view_appointments_flow"] = None
                        graph_input.update(
                            {
                                "booking_flow": booking_turn.booking_flow.model_dump(
                                    mode="json"
                                ),
                                "application_response": booking_turn.response or None,
                                "pending_booking_proposal": (
                                    booking_turn.pending_proposal.model_dump(mode="json")
                                    if booking_turn.pending_proposal is not None
                                    else None
                                ),
                            }
                        )
                        if booking_turn.booking_flow.active:
                            graph_input["booking_discovery"] = None
                    if getattr(self._graph, "_receptionist_tools_enabled", False):
                        graph_input.update(
                            {
                                "working_messages": [],
                                "pending_tool_calls": [],
                                "tool_rounds": 0,
                                "tool_events": [],
                            }
                        )
                    graph_output = self._graph.invoke(
                        graph_input,
                        config=graph_config,
                    )
            response = str(graph_output.get("response", "")).strip()
            if not response:
                raise AgentExecutionError("The agent graph returned no response.")
        except Exception as exc:
            conversation.status = "failed"
            event.status = "failed"
            event.error_message = f"Agent execution failed: {type(exc).__name__}"
            session.commit()
            logger.error(
                "agent_turn_failed thread_id=%s provider=%s model=%s error_type=%s",
                conversation.thread_id,
                self._provider,
                self._model_name,
                type(exc).__name__,
            )
            raise AgentExecutionError("The AI provider request failed.") from exc

        session.add(
            AIMessage(
                id=self._sqlite_next_id(session, AIMessage),
                conversation_id=conversation.id,
                role="assistant",
                content=response,
            )
        )
        tool_events = graph_output.get("tool_events", [])
        if isinstance(tool_events, list):
            for tool_event in tool_events:
                if not isinstance(tool_event, dict):
                    continue
                tool_name = str(tool_event.get("tool_name", "unknown"))[:128]
                result_status = str(
                    tool_event.get("result_status", "unknown")
                )[:64]
                audit_status = (
                    "failed"
                    if tool_event.get("status") == "failed"
                    else "succeeded"
                )
                session.add(
                    AIEvent(
                        id=self._sqlite_next_id(session, AIEvent),
                        conversation_id=conversation.id,
                        event_type=f"tool_{result_status}"[:64],
                        node_name=tool_name,
                        model_name=None,
                        status=audit_status,
                        error_message=(
                            "The read-only tool could not complete."
                            if audit_status == "failed"
                            else None
                        ),
                    )
                )
        booking_events = graph_output.get("booking_events", [])
        if isinstance(booking_events, list):
            for booking_event in booking_events:
                if not isinstance(booking_event, dict):
                    continue
                event_type = str(
                    booking_event.get("event_type", "booking_event")
                )[:64]
                event_status = (
                    "failed"
                    if booking_event.get("status") == "failed"
                    else "succeeded"
                )
                session.add(
                    AIEvent(
                        id=self._sqlite_next_id(session, AIEvent),
                        conversation_id=conversation.id,
                        event_type=event_type,
                        node_name="booking_confirmation",
                        status=event_status,
                    )
                )
        cancellation_events = graph_output.get("cancellation_events", [])
        if isinstance(cancellation_events, list):
            for cancellation_event in cancellation_events:
                if not isinstance(cancellation_event, dict):
                    continue
                event_type = str(
                    cancellation_event.get("event_type", "cancellation_event")
                )[:64]
                event_status = (
                    "failed"
                    if cancellation_event.get("status") == "failed"
                    else "succeeded"
                )
                session.add(
                    AIEvent(
                        id=self._sqlite_next_id(session, AIEvent),
                        conversation_id=conversation.id,
                        event_type=event_type,
                        node_name="cancellation_confirmation",
                        status=event_status,
                    )
                )
        reschedule_events = graph_output.get("reschedule_events", [])
        if isinstance(reschedule_events, list):
            for reschedule_event in reschedule_events:
                if not isinstance(reschedule_event, dict):
                    continue
                event_type = str(
                    reschedule_event.get("event_type", "reschedule_event")
                )[:64]
                event_status = (
                    "failed"
                    if reschedule_event.get("status") == "failed"
                    else "succeeded"
                )
                session.add(
                    AIEvent(
                        id=self._sqlite_next_id(session, AIEvent),
                        conversation_id=conversation.id,
                        event_type=event_type,
                        node_name="reschedule_confirmation",
                        status=event_status,
                    )
                )
        conversation.status = "completed"
        event.status = "succeeded"

        # Record outcome safely if outcome service is available
        if self._outcome_service is not None:
            last_op = graph_output.get("last_operation_result")
            if isinstance(last_op, dict):
                op_type = last_op.get("operation_type")
                if op_type == "BOOK" and last_op.get("status") in {"SUCCESS", "ALREADY_EXECUTED"}:
                    appt_id = last_op.get("appointment_id")
                    ref = last_op.get("appointment_reference")
                    summary = f"Booked appointment {ref}." if ref else "Booked appointment."
                    self._outcome_service.record_outcome(
                        session,
                        thread_id=conversation.thread_id,
                        outcome_type="BOOKED",
                        status="SUCCESS",
                        summary=summary,
                        appointment_id=appt_id,
                        idempotency_key=f"outcome_book_{appt_id}_{conversation.thread_id}",
                    )
                elif op_type == "CANCEL" and last_op.get("status") in {"SUCCESS", "ALREADY_EXECUTED"}:
                    appt_id = last_op.get("appointment_id")
                    ref = last_op.get("appointment_reference")
                    summary = f"Cancelled appointment {ref}." if ref else "Cancelled appointment."
                    self._outcome_service.record_outcome(
                        session,
                        thread_id=conversation.thread_id,
                        outcome_type="CANCELLED",
                        status="SUCCESS",
                        summary=summary,
                        appointment_id=appt_id,
                        idempotency_key=f"outcome_cancel_{appt_id}_{conversation.thread_id}",
                    )
                elif op_type == "RESCHEDULE" and last_op.get("status") in {"SUCCESS", "ALREADY_EXECUTED"}:
                    source_id = last_op.get("source_appointment_id")
                    ref = last_op.get("replacement_reference")
                    summary = f"Rescheduled appointment to {ref}." if ref else "Rescheduled appointment."
                    self._outcome_service.record_outcome(
                        session,
                        thread_id=conversation.thread_id,
                        outcome_type="RESCHEDULED",
                        status="SUCCESS",
                        summary=summary,
                        appointment_id=source_id,
                        idempotency_key=f"outcome_reschedule_{source_id}_{conversation.thread_id}",
                    )

        session.commit()

        logger.info(
            "agent_turn_completed thread_id=%s conversation_id=%s",
            thread_id,
            conversation.id,
        )
        return AgentTurnResult(
            conversation_id=conversation.id,
            thread_id=conversation.thread_id,
            response=response,
            provider=self._provider,
            model=self._model_name,
        )

    @staticmethod
    def _sqlite_next_id(session: Session, model: type) -> int | None:
        bind = session.get_bind()
        if bind.dialect.name != "sqlite":
            return None
        current = session.scalar(select(func.max(model.id))) or 0
        return int(current) + 1
