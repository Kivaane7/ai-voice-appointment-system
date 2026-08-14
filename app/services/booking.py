"""Transactional appointment booking execution behind future HITL approval."""

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Literal
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ValidationError
from sqlalchemy import or_, select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session, sessionmaker

from app.agent.booking import BookingProposal
from app.db.models.appointment import (
    BLOCKING_APPOINTMENT_STATUSES,
    Appointment,
    AppointmentHold,
    AppointmentStatusHistory,
    AvailabilityRule,
    BlockedPeriod,
    Customer,
    Location,
    Service,
    Staff,
    StaffService,
)
from app.db.models.tenancy import Organisation
from app.services.calendar_sync import CalendarSyncService
from app.services.reminders import ReminderService

BookingResultStatus = Literal[
    "SUCCESS",
    "ALREADY_EXECUTED",
    "SLOT_CONFLICT",
    "VALIDATION_ERROR",
    "CUSTOMER_CONFLICT",
    "FAILED",
]


class BookingResult(BaseModel):
    """Customer-safe result returned by the booking application boundary."""

    status: BookingResultStatus
    message: str
    appointment_id: int | None = None
    appointment_reference: str | None = None
    customer_id: int | None = None
    starts_at: datetime | None = None
    ends_at: datetime | None = None


class BookingValidationError(ValueError):
    """Raised when trusted database state does not validate the proposal."""


class BookingSlotConflictError(RuntimeError):
    """Raised when final availability no longer contains the exact slot."""


class BookingCustomerConflictError(RuntimeError):
    """Raised when a proposal customer reference cannot be trusted."""


def _database_error_details(error: DBAPIError) -> tuple[str | None, str | None]:
    original = error.orig
    diagnostics = getattr(original, "diag", None)
    constraint = getattr(diagnostics, "constraint_name", None)
    sqlstate = getattr(original, "sqlstate", None)
    return constraint, sqlstate


class BookingExecutionService:
    """Validate and atomically execute one complete booking proposal."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        now_factory: Callable[[], datetime] | None = None,
        reminder_service: ReminderService | None = None,
        calendar_sync_service: CalendarSyncService | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._now_factory = now_factory or (lambda: datetime.now(timezone.utc))
        self._reminder_service = reminder_service or ReminderService(
            now_factory=self._now_factory
        )
        self._calendar_sync_service = calendar_sync_service or CalendarSyncService(
            now_factory=self._now_factory
        )

    def execute(self, proposal: BookingProposal) -> BookingResult:
        """Return success only after the appointment transaction commits."""

        try:
            validated = BookingProposal.model_validate(
                proposal.model_dump(mode="python", warnings=False)
            )
        except (AttributeError, TypeError, ValueError, ValidationError):
            return BookingResult(
                status="VALIDATION_ERROR",
                message="The booking proposal is incomplete or invalid.",
            )

        if validated.idempotency_key is None:
            return BookingResult(
                status="VALIDATION_ERROR",
                message="The booking proposal has no execution identity.",
            )

        with self._session_factory() as session:
            try:
                existing = self._appointment_for_idempotency(
                    session,
                    validated.idempotency_key,
                )
                if existing is not None:
                    return self._result_for_existing(existing)

                service = self._validate_domain(session, validated)
                if not self._exact_slot_is_available(session, validated, service):
                    raise BookingSlotConflictError
                customer = self._resolve_customer(session, validated)
                appointment = self._create_appointment(
                    session,
                    validated,
                    customer,
                )
                self._before_appointment_write()
                session.add(appointment)
                session.flush()
                self._after_appointment_flush()
                session.add(
                    AppointmentStatusHistory(
                        appointment_id=appointment.id,
                        status="CONFIRMED",
                        reason="Created from confirmed booking proposal.",
                    )
                )
                self._reminder_service.create_for_appointment(session, appointment)
                self._calendar_sync_service.request_create(session, appointment)
                session.commit()
            except BookingValidationError:
                session.rollback()
                return BookingResult(
                    status="VALIDATION_ERROR",
                    message="The booking details no longer match active business data.",
                )
            except BookingCustomerConflictError:
                session.rollback()
                return BookingResult(
                    status="CUSTOMER_CONFLICT",
                    message="The customer identity could not be resolved safely.",
                )
            except BookingSlotConflictError:
                session.rollback()
                return BookingResult(
                    status="SLOT_CONFLICT",
                    message="The selected appointment time is no longer available.",
                )
            except DBAPIError as error:
                session.rollback()
                duplicate = self._load_duplicate_after_rollback(
                    validated.idempotency_key
                )
                if duplicate is not None:
                    return self._result_for_existing(duplicate)
                constraint, sqlstate = _database_error_details(error)
                if (
                    constraint == "excl_appointments_staff_active_overlap"
                    or sqlstate in {"23P01", "40P01"}
                ):
                    return BookingResult(
                        status="SLOT_CONFLICT",
                        message="The selected appointment time is no longer available.",
                    )
                return BookingResult(
                    status="FAILED",
                    message="The appointment could not be created.",
                )
            except Exception:
                session.rollback()
                return BookingResult(
                    status="FAILED",
                    message="The appointment could not be created.",
                )

        return BookingResult(
            status="SUCCESS",
            message="Your appointment is confirmed.",
            appointment_id=appointment.id,
            appointment_reference=appointment.reference,
            customer_id=appointment.customer_id,
            starts_at=appointment.start_time,
            ends_at=appointment.end_time,
        )

    @staticmethod
    def _appointment_for_idempotency(
        session: Session,
        idempotency_key: str,
    ) -> Appointment | None:
        return session.scalar(
            select(Appointment).where(
                Appointment.booking_idempotency_key == idempotency_key
            )
        )

    def _load_duplicate_after_rollback(
        self,
        idempotency_key: str,
    ) -> Appointment | None:
        with self._session_factory() as lookup_session:
            return self._appointment_for_idempotency(
                lookup_session,
                idempotency_key,
            )

    @staticmethod
    def _result_for_existing(appointment: Appointment) -> BookingResult:
        return BookingResult(
            status="ALREADY_EXECUTED",
            message="This booking proposal was already confirmed.",
            appointment_id=appointment.id,
            appointment_reference=appointment.reference,
            customer_id=appointment.customer_id,
            starts_at=appointment.start_time,
            ends_at=appointment.end_time,
        )

    def _validate_domain(
        self,
        session: Session,
        proposal: BookingProposal,
    ) -> Service:
        now = self._now_factory()
        slot = proposal.selected_slot
        if (
            now.utcoffset() is None
            or slot.start_time.utcoffset() is None
            or slot.end_time.utcoffset() is None
            or slot.start_time <= now
        ):
            raise BookingValidationError
        if proposal.expires_at is not None and proposal.expires_at <= now:
            raise BookingValidationError

        organisation = session.scalar(
            select(Organisation).where(Organisation.id == proposal.organisation_id)
        )
        if organisation is None:
            raise BookingValidationError
        try:
            ZoneInfo(organisation.timezone)
        except ZoneInfoNotFoundError as error:
            raise BookingValidationError from error

        service = session.scalar(
            select(Service).where(
                Service.id == slot.service_id,
                Service.organisation_id == proposal.organisation_id,
                Service.is_active.is_(True),
            )
        )
        if service is None:
            raise BookingValidationError
        if slot.end_time - slot.start_time != timedelta(
            minutes=service.duration_minutes
        ):
            raise BookingValidationError

        staff = session.scalar(
            select(Staff).where(
                Staff.id == slot.staff_id,
                Staff.organisation_id == proposal.organisation_id,
                Staff.is_active.is_(True),
            )
        )
        if staff is None:
            raise BookingValidationError
        assignment = session.scalar(
            select(StaffService).where(
                StaffService.staff_id == staff.id,
                StaffService.service_id == service.id,
            )
        )
        if assignment is None:
            raise BookingValidationError

        if slot.location_id is not None:
            location = session.scalar(
                select(Location).where(
                    Location.id == slot.location_id,
                    Location.organisation_id == proposal.organisation_id,
                    Location.is_active.is_(True),
                )
            )
            if location is None:
                raise BookingValidationError
        return service

    def _exact_slot_is_available(
        self,
        session: Session,
        proposal: BookingProposal,
        service: Service,
    ) -> bool:
        slot = proposal.selected_slot
        organisation_timezone = session.scalar(
            select(Organisation.timezone).where(
                Organisation.id == proposal.organisation_id
            )
        )
        if not organisation_timezone:
            return False
        timezone_info = ZoneInfo(organisation_timezone)
        local_start = slot.start_time.astimezone(timezone_info)
        local_end = slot.end_time.astimezone(timezone_info)
        if local_start.date() != local_end.date():
            return False

        rule_query = select(AvailabilityRule.id).where(
            AvailabilityRule.organisation_id == proposal.organisation_id,
            AvailabilityRule.staff_id == slot.staff_id,
            AvailabilityRule.day_of_week == local_start.weekday(),
            AvailabilityRule.start_time <= local_start.timetz().replace(tzinfo=None),
            AvailabilityRule.end_time >= local_end.timetz().replace(tzinfo=None),
        )
        if slot.location_id is not None:
            rule_query = rule_query.where(
                AvailabilityRule.location_id == slot.location_id
            )
        if session.scalar(rule_query) is None:
            return False

        appointment = session.scalar(
            select(Appointment.id).where(
                Appointment.organisation_id == proposal.organisation_id,
                Appointment.staff_id == slot.staff_id,
                Appointment.status.in_(BLOCKING_APPOINTMENT_STATUSES),
                Appointment.start_time < slot.end_time,
                Appointment.end_time > slot.start_time,
            )
        )
        if appointment is not None:
            return False

        hold = session.scalar(
            select(AppointmentHold.id).where(
                AppointmentHold.organisation_id == proposal.organisation_id,
                AppointmentHold.staff_id == slot.staff_id,
                AppointmentHold.expires_at > self._now_factory(),
                AppointmentHold.start_time < slot.end_time,
                AppointmentHold.end_time > slot.start_time,
            )
        )
        if hold is not None:
            return False

        blocked = session.scalar(
            select(BlockedPeriod.id).where(
                BlockedPeriod.organisation_id == proposal.organisation_id,
                or_(
                    BlockedPeriod.staff_id.is_(None),
                    BlockedPeriod.staff_id == slot.staff_id,
                ),
                BlockedPeriod.start_datetime < slot.end_time,
                BlockedPeriod.end_datetime > slot.start_time,
            )
        )
        return blocked is None and service.is_active

    def _resolve_customer(
        self,
        session: Session,
        proposal: BookingProposal,
    ) -> Customer:
        if (
            proposal.existing_customer is None
            and proposal.customer_draft is None
        ):
            raise BookingCustomerConflictError
        if proposal.existing_customer is not None:
            reference = proposal.existing_customer
            customer = session.scalar(
                select(Customer).where(
                    Customer.id == reference.customer_id,
                    Customer.organisation_id == proposal.organisation_id,
                    Customer.phone == reference.normalized_phone,
                )
            )
            if customer is None:
                raise BookingCustomerConflictError
            return customer

        draft = proposal.customer_draft
        if draft is None:
            raise BookingCustomerConflictError
        customer_id = session.scalar(
            postgresql_insert(Customer)
            .values(
                organisation_id=proposal.organisation_id,
                name=draft.name,
                phone=draft.normalized_phone,
                email=draft.normalized_email,
            )
            .on_conflict_do_nothing(
                index_elements=["organisation_id", "phone"]
            )
            .returning(Customer.id)
        )
        if customer_id is not None:
            customer_query = select(Customer).where(Customer.id == customer_id)
        else:
            customer_query = select(Customer).where(
                Customer.organisation_id == proposal.organisation_id,
                Customer.phone == draft.normalized_phone,
            )
        customer = session.scalar(customer_query)
        if customer is None:
            raise BookingCustomerConflictError
        return customer

    @staticmethod
    def _create_appointment(
        session: Session,
        proposal: BookingProposal,
        customer: Customer,
    ) -> Appointment:
        del session
        slot = proposal.selected_slot
        return Appointment(
            organisation_id=proposal.organisation_id,
            customer_id=customer.id,
            service_id=slot.service_id,
            staff_id=slot.staff_id,
            location_id=slot.location_id,
            reference=f"APT-{uuid4().hex[:20].upper()}",
            booking_idempotency_key=proposal.idempotency_key,
            start_time=slot.start_time,
            end_time=slot.end_time,
            status="CONFIRMED",
        )

    def _before_appointment_write(self) -> None:
        """Test seam used to synchronize real concurrent transactions."""

    def _after_appointment_flush(self) -> None:
        """Test seam used to verify rollback after database insertion."""
