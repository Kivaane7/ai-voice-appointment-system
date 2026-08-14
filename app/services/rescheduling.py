"""Tenant-safe transactional appointment rescheduling."""

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session, sessionmaker

from app.agent.booking import DisplayedSlotOption
from app.agent.rescheduling import RescheduleProposal
from app.db.models.appointment import (
    Appointment,
    AppointmentOperation,
    AppointmentStatusHistory,
    Customer,
    Location,
    Service,
    Staff,
    StaffService,
)
from app.services.availability import AvailabilityService
from app.services.calendar_sync import CalendarSyncService
from app.services.reminders import ReminderService

RescheduleResultStatus = Literal[
    "SUCCESS",
    "ALREADY_EXECUTED",
    "SLOT_CONFLICT",
    "NO_CHANGE",
    "VALIDATION_ERROR",
    "NOT_ELIGIBLE",
    "FAILED",
]


class RescheduleResult(BaseModel):
    """Customer-safe outcome of the controlled reschedule boundary."""

    status: RescheduleResultStatus
    message: str
    source_appointment_id: int | None = None
    replacement_appointment_id: int | None = None
    replacement_reference: str | None = None
    service_name: str | None = None
    staff_name: str | None = None
    location_name: str | None = None
    starts_at: datetime | None = None
    ends_at: datetime | None = None
    alternatives: list[DisplayedSlotOption] = Field(default_factory=list)


class RescheduleExecutionService:
    """Revalidate and atomically create one replacement appointment."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        now_factory: Callable[[], datetime] | None = None,
        result_limit: int = 3,
        reminder_service: ReminderService | None = None,
        calendar_sync_service: CalendarSyncService | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._now_factory = now_factory or (lambda: datetime.now(timezone.utc))
        self._result_limit = max(1, min(result_limit, 3))
        self._reminder_service = reminder_service or ReminderService(
            now_factory=self._now_factory
        )
        self._calendar_sync_service = calendar_sync_service or CalendarSyncService(
            now_factory=self._now_factory
        )

    def execute(self, proposal: RescheduleProposal) -> RescheduleResult:
        try:
            validated = RescheduleProposal.model_validate(
                proposal.model_dump(mode="python", warnings=False)
            )
        except (AttributeError, TypeError, ValueError, ValidationError):
            return RescheduleResult(
                status="VALIDATION_ERROR",
                message="The reschedule request is incomplete or invalid.",
            )
        if validated.idempotency_key is None:
            return RescheduleResult(
                status="VALIDATION_ERROR",
                message="The reschedule request has no execution identity.",
            )

        with self._session_factory() as session:
            try:
                existing = self._operation_for_key(
                    session, validated.idempotency_key
                )
                if existing is not None and existing.status == "SUCCEEDED":
                    return self._existing_result(session, existing)

                source = session.scalar(
                    select(Appointment)
                    .where(
                        Appointment.id
                        == validated.source_appointment.appointment_id,
                        Appointment.organisation_id
                        == validated.source_appointment.organisation_id,
                        Appointment.reference
                        == validated.source_appointment.appointment_reference,
                    )
                    .with_for_update()
                )
                if not self._source_is_eligible(session, source, validated):
                    session.rollback()
                    return RescheduleResult(
                        status="NOT_ELIGIBLE",
                        message="The appointment could not be rescheduled.",
                    )
                if self._same_slot(source, validated):
                    session.rollback()
                    return RescheduleResult(
                        status="NO_CHANGE",
                        message=(
                            "The appointment is already scheduled for that slot. "
                            "Please choose another option."
                        ),
                    )

                if not self._target_is_available(session, source, validated):
                    session.rollback()
                    return self._slot_conflict_result(validated)

                operation = AppointmentOperation(
                    organisation_id=source.organisation_id,
                    appointment_id=source.id,
                    operation_type="RESCHEDULE",
                    idempotency_key=validated.idempotency_key,
                    status="PENDING",
                )
                session.add(operation)
                source.status = "RESCHEDULED"
                session.add(
                    AppointmentStatusHistory(
                        appointment_id=source.id,
                        status="RESCHEDULED",
                        reason=(
                            "Replaced after explicit customer reschedule confirmation."
                        ),
                    )
                )
                # The source must stop blocking before the replacement insert,
                # especially when the customer selected the same staff.
                session.flush()

                target = validated.target_slot
                replacement = Appointment(
                    organisation_id=source.organisation_id,
                    customer_id=source.customer_id,
                    service_id=source.service_id,
                    staff_id=target.staff_id,
                    location_id=target.location_id,
                    reference=f"APT-{uuid4().hex[:20].upper()}",
                    booking_idempotency_key=validated.idempotency_key,
                    start_time=target.start_time,
                    end_time=target.end_time,
                    status="CONFIRMED",
                    notes="Replacement created by controlled rescheduling.",
                )
                self._before_replacement_write()
                session.add(replacement)
                session.flush()
                self._after_replacement_flush()
                session.add(
                    AppointmentStatusHistory(
                        appointment_id=replacement.id,
                        status="CONFIRMED",
                        reason="Created as a confirmed replacement appointment.",
                    )
                )
                operation.result_appointment_id = replacement.id
                operation.status = "SUCCEEDED"
                operation.completed_at = self._now_factory()
                self._reminder_service.invalidate_for_appointment(
                    session,
                    organisation_id=source.organisation_id,
                    appointment_id=source.id,
                    status="CANCELLED",
                    reason="Appointment was rescheduled.",
                )
                self._reminder_service.create_for_appointment(session, replacement)
                self._calendar_sync_service.request_cancel(session, source)
                self._calendar_sync_service.request_create(session, replacement)
                session.commit()
            except DBAPIError as error:
                session.rollback()
                duplicate = self._load_duplicate(validated.idempotency_key)
                if duplicate is not None and duplicate.status == "SUCCEEDED":
                    with self._session_factory() as lookup:
                        return self._existing_result(lookup, duplicate)
                constraint, sqlstate = self._database_error_details(error)
                if (
                    constraint == "excl_appointments_staff_active_overlap"
                    or sqlstate in {"23P01", "40P01"}
                ):
                    return self._slot_conflict_result(validated)
                return RescheduleResult(
                    status="FAILED",
                    message="The appointment could not be rescheduled.",
                )
            except Exception:
                session.rollback()
                return RescheduleResult(
                    status="FAILED",
                    message="The appointment could not be rescheduled.",
                )

        return RescheduleResult(
            status="SUCCESS",
            message="Your appointment has been rescheduled.",
            source_appointment_id=source.id,
            replacement_appointment_id=replacement.id,
            replacement_reference=replacement.reference,
            service_name=validated.source_appointment.service_name,
            staff_name=validated.target_slot.staff_name,
            location_name=validated.target_slot.location_name,
            starts_at=replacement.start_time,
            ends_at=replacement.end_time,
        )

    @staticmethod
    def _database_error_details(error: DBAPIError) -> tuple[str | None, str | None]:
        original = error.orig
        diagnostics = getattr(original, "diag", None)
        return (
            getattr(diagnostics, "constraint_name", None),
            getattr(original, "sqlstate", None),
        )

    @staticmethod
    def _operation_for_key(
        session: Session, idempotency_key: str
    ) -> AppointmentOperation | None:
        return session.scalar(
            select(AppointmentOperation).where(
                AppointmentOperation.idempotency_key == idempotency_key,
                AppointmentOperation.operation_type == "RESCHEDULE",
            )
        )

    def _load_duplicate(self, idempotency_key: str) -> AppointmentOperation | None:
        with self._session_factory() as session:
            return self._operation_for_key(session, idempotency_key)

    @staticmethod
    def _existing_result(
        session: Session, operation: AppointmentOperation
    ) -> RescheduleResult:
        replacement = (
            session.get(Appointment, operation.result_appointment_id)
            if operation.result_appointment_id is not None
            else None
        )
        if replacement is None:
            return RescheduleResult(
                status="FAILED",
                message="The appointment could not be rescheduled.",
            )
        service = session.get(Service, replacement.service_id)
        staff = session.get(Staff, replacement.staff_id)
        location = (
            session.get(Location, replacement.location_id)
            if replacement.location_id is not None
            else None
        )
        return RescheduleResult(
            status="ALREADY_EXECUTED",
            message="This reschedule was already completed.",
            source_appointment_id=operation.appointment_id,
            replacement_appointment_id=replacement.id,
            replacement_reference=replacement.reference,
            service_name=service.name if service is not None else None,
            staff_name=staff.name if staff is not None else None,
            location_name=location.name if location is not None else None,
            starts_at=replacement.start_time,
            ends_at=replacement.end_time,
        )

    def _source_is_eligible(
        self,
        session: Session,
        source: Appointment | None,
        proposal: RescheduleProposal,
    ) -> bool:
        if source is None:
            return False
        trusted = proposal.source_appointment
        now = self._now_factory()
        customer = session.scalar(
            select(Customer).where(
                Customer.id == trusted.customer_id,
                Customer.organisation_id == trusted.organisation_id,
                Customer.phone == trusted.normalized_phone,
            )
        )
        service = session.scalar(
            select(Service).where(
                Service.id == source.service_id,
                Service.organisation_id == source.organisation_id,
                Service.is_active.is_(True),
            )
        )
        target = proposal.target_slot
        staff = session.scalar(
            select(Staff).where(
                Staff.id == target.staff_id,
                Staff.organisation_id == source.organisation_id,
                Staff.is_active.is_(True),
            )
        )
        assignment = session.scalar(
            select(StaffService).where(
                StaffService.staff_id == target.staff_id,
                StaffService.service_id == source.service_id,
            )
        )
        location_valid = target.location_id is None or session.scalar(
            select(Location.id).where(
                Location.id == target.location_id,
                Location.organisation_id == source.organisation_id,
                Location.is_active.is_(True),
            )
        ) is not None
        return bool(
            now.utcoffset() is not None
            and customer is not None
            and service is not None
            and staff is not None
            and assignment is not None
            and location_valid
            and source.customer_id == trusted.customer_id
            and source.service_id == trusted.service_id == target.service_id
            and source.staff_id == trusted.staff_id
            and source.location_id == trusted.location_id
            and source.status in {"PENDING", "CONFIRMED"}
            and source.status == trusted.status
            and source.start_time == trusted.starts_at
            and source.end_time == trusted.ends_at
            and source.start_time > now
            and target.start_time > now
            and target.end_time - target.start_time
            == timedelta(minutes=service.duration_minutes)
            and target.duration_minutes == service.duration_minutes
            and (
                proposal.expires_at is None
                or proposal.expires_at > now
            )
        )

    @staticmethod
    def _same_slot(
        source: Appointment, proposal: RescheduleProposal
    ) -> bool:
        target = proposal.target_slot
        return bool(
            source.staff_id == target.staff_id
            and source.location_id == target.location_id
            and source.start_time == target.start_time
            and source.end_time == target.end_time
        )

    def _target_is_available(
        self,
        session: Session,
        source: Appointment,
        proposal: RescheduleProposal,
    ) -> bool:
        target = proposal.target_slot
        slots = AvailabilityService(
            session,
            source.organisation_id,
            now_factory=self._now_factory,
        ).get_available_slots(
            service_id=source.service_id,
            requested_date=target.start_time.date(),
            staff_id=target.staff_id,
            exclude_appointment_id=source.id,
            limit=50,
        )
        return any(
            slot.staff_id == target.staff_id
            and slot.location_id == target.location_id
            and slot.starts_at == target.start_time
            and slot.ends_at == target.end_time
            for slot in slots
        )

    def _slot_conflict_result(
        self, proposal: RescheduleProposal
    ) -> RescheduleResult:
        alternatives: list[DisplayedSlotOption] = []
        source = proposal.source_appointment
        with self._session_factory() as session:
            slots = AvailabilityService(
                session,
                source.organisation_id,
                now_factory=self._now_factory,
            ).get_available_slots(
                service_id=source.service_id,
                requested_date=proposal.requested_date,
                exclude_appointment_id=source.appointment_id,
                limit=50,
            )
            if proposal.time_preference != "any":
                windows = {
                    "morning": (0, 12),
                    "afternoon": (12, 17),
                    "evening": (17, 24),
                }
                start_hour, end_hour = windows[proposal.time_preference]
                slots = [
                    slot
                    for slot in slots
                    if start_hour <= slot.starts_at.hour < end_hour
                ]
            generated_at = self._now_factory()
            alternatives = [
                DisplayedSlotOption(
                    ordinal=index,
                    organisation_id=source.organisation_id,
                    service_id=source.service_id,
                    service_name=source.service_name,
                    staff_id=slot.staff_id,
                    staff_name=slot.staff_name,
                    location_id=slot.location_id,
                    location_name=slot.location_name,
                    start_time=slot.starts_at,
                    end_time=slot.ends_at,
                    duration_minutes=int(
                        (slot.ends_at - slot.starts_at).total_seconds() // 60
                    ),
                    generated_at=generated_at,
                )
                for index, slot in enumerate(slots[: self._result_limit], start=1)
            ]
        return RescheduleResult(
            status="SLOT_CONFLICT",
            message="That slot is no longer available.",
            alternatives=alternatives,
        )

    def _before_replacement_write(self) -> None:
        """Test seam for synchronizing real concurrent transactions."""

    def _after_replacement_flush(self) -> None:
        """Test seam for verifying transaction rollback."""
