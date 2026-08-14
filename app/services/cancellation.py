"""Tenant-safe verification and transactional cancellation execution."""

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ValidationError
from sqlalchemy import select
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session, sessionmaker

from app.agent.cancellation import CancellationProposal, VerifiedAppointment
from app.db.models.appointment import (
    Appointment,
    AppointmentOperation,
    AppointmentStatusHistory,
    Customer,
    Location,
    Service,
    Staff,
)
from app.db.models.tenancy import Organisation
from app.services.calendar_sync import CalendarSyncService
from app.services.reminders import ReminderService


class CancellationVerificationService:
    """Resolve one future active appointment without leaking mismatch details."""

    def __init__(
        self,
        session: Session,
        *,
        organisation_slug: str,
        now_factory: Callable[[], datetime] | None = None,
    ) -> None:
        self._session = session
        self._organisation_slug = organisation_slug
        self._now_factory = now_factory or (lambda: datetime.now(timezone.utc))

    def verify(
        self,
        *,
        appointment_reference: str,
        normalized_phone: str,
    ) -> VerifiedAppointment | None:
        now = self._now_factory()
        if now.utcoffset() is None:
            return None
        row = self._session.execute(
            select(Appointment, Customer, Service, Staff, Location)
            .join(Organisation, Organisation.id == Appointment.organisation_id)
            .join(Customer, Customer.id == Appointment.customer_id)
            .join(Service, Service.id == Appointment.service_id)
            .join(Staff, Staff.id == Appointment.staff_id)
            .outerjoin(Location, Location.id == Appointment.location_id)
            .where(
                Organisation.slug == self._organisation_slug,
                Appointment.reference == appointment_reference.strip().upper(),
                Customer.phone == normalized_phone,
                Appointment.status.in_(("PENDING", "CONFIRMED")),
                Appointment.start_time > now,
            )
        ).one_or_none()
        if row is None:
            return None
        appointment, customer, service, staff, location = row
        return VerifiedAppointment(
            organisation_id=appointment.organisation_id,
            appointment_id=appointment.id,
            customer_id=customer.id,
            service_id=appointment.service_id,
            staff_id=appointment.staff_id,
            location_id=appointment.location_id,
            appointment_reference=appointment.reference,
            normalized_phone=customer.phone,
            status=appointment.status,
            service_name=service.name,
            staff_name=staff.name,
            location_name=location.name if location is not None else None,
            starts_at=appointment.start_time,
            ends_at=appointment.end_time,
        )

    def find_future_active_by_phone(
        self,
        *,
        normalized_phone: str,
        limit: int = 5,
    ) -> list[VerifiedAppointment]:
        """Return bounded tenant-safe future active appointments for a phone."""

        now = self._now_factory()
        if now.utcoffset() is None:
            return []
        rows = self._session.execute(
            select(Appointment, Customer, Service, Staff, Location)
            .join(Organisation, Organisation.id == Appointment.organisation_id)
            .join(Customer, Customer.id == Appointment.customer_id)
            .join(Service, Service.id == Appointment.service_id)
            .join(Staff, Staff.id == Appointment.staff_id)
            .outerjoin(Location, Location.id == Appointment.location_id)
            .where(
                Organisation.slug == self._organisation_slug,
                Customer.phone == normalized_phone,
                Appointment.status.in_(("PENDING", "CONFIRMED")),
                Appointment.start_time > now,
            )
            .order_by(Appointment.start_time.asc(), Appointment.id.asc())
            .limit(max(1, min(limit, 10)))
        ).all()
        return [
            VerifiedAppointment(
                organisation_id=appointment.organisation_id,
                appointment_id=appointment.id,
                customer_id=customer.id,
                service_id=appointment.service_id,
                staff_id=appointment.staff_id,
                location_id=appointment.location_id,
                appointment_reference=appointment.reference,
                normalized_phone=customer.phone,
                status=appointment.status,
                service_name=service.name,
                staff_name=staff.name,
                location_name=location.name if location is not None else None,
                starts_at=appointment.start_time,
                ends_at=appointment.end_time,
            )
            for appointment, customer, service, staff, location in rows
        ]


CancellationResultStatus = Literal[
    "SUCCESS",
    "ALREADY_EXECUTED",
    "VALIDATION_ERROR",
    "NOT_ELIGIBLE",
    "FAILED",
]


class CancellationResult(BaseModel):
    """Customer-safe cancellation execution outcome."""

    status: CancellationResultStatus
    message: str
    appointment_id: int | None = None
    appointment_reference: str | None = None


class CancellationExecutionService:
    """Revalidate and atomically cancel one verified appointment."""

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

    def execute(self, proposal: CancellationProposal) -> CancellationResult:
        try:
            validated = CancellationProposal.model_validate(
                proposal.model_dump(mode="python", warnings=False)
            )
        except (AttributeError, TypeError, ValueError, ValidationError):
            return CancellationResult(
                status="VALIDATION_ERROR",
                message="The cancellation request is incomplete or invalid.",
            )
        if validated.idempotency_key is None:
            return CancellationResult(
                status="VALIDATION_ERROR",
                message="The cancellation request has no execution identity.",
            )

        with self._session_factory() as session:
            try:
                existing = self._operation_for_key(
                    session,
                    validated.idempotency_key,
                )
                if existing is not None and existing.status == "SUCCEEDED":
                    return self._existing_result(session, existing)

                trusted = validated.appointment
                appointment = session.scalar(
                    select(Appointment)
                    .where(
                        Appointment.id == trusted.appointment_id,
                        Appointment.organisation_id == trusted.organisation_id,
                        Appointment.reference == trusted.appointment_reference,
                    )
                    .with_for_update()
                )
                if not self._is_still_eligible(session, appointment, validated):
                    session.rollback()
                    return CancellationResult(
                        status="NOT_ELIGIBLE",
                        message="The appointment could not be cancelled.",
                    )

                operation = AppointmentOperation(
                    organisation_id=trusted.organisation_id,
                    appointment_id=trusted.appointment_id,
                    operation_type="CANCEL",
                    idempotency_key=validated.idempotency_key,
                    status="PENDING",
                )
                session.add(operation)
                session.flush()
                appointment.status = "CANCELLED"
                session.add(
                    AppointmentStatusHistory(
                        appointment_id=appointment.id,
                        status="CANCELLED",
                        reason="Cancelled after explicit customer confirmation.",
                    )
                )
                operation.status = "SUCCEEDED"
                operation.completed_at = self._now_factory()
                self._reminder_service.invalidate_for_appointment(
                    session,
                    organisation_id=appointment.organisation_id,
                    appointment_id=appointment.id,
                    status="CANCELLED",
                    reason="Appointment was cancelled.",
                )
                self._calendar_sync_service.request_cancel(session, appointment)
                session.commit()
            except DBAPIError:
                session.rollback()
                duplicate = self._load_duplicate(validated.idempotency_key)
                if duplicate is not None and duplicate.status == "SUCCEEDED":
                    with self._session_factory() as lookup:
                        return self._existing_result(lookup, duplicate)
                return CancellationResult(
                    status="FAILED",
                    message="The appointment could not be cancelled.",
                )
            except Exception:
                session.rollback()
                return CancellationResult(
                    status="FAILED",
                    message="The appointment could not be cancelled.",
                )

        return CancellationResult(
            status="SUCCESS",
            message="Your appointment has been cancelled.",
            appointment_id=appointment.id,
            appointment_reference=appointment.reference,
        )

    @staticmethod
    def _operation_for_key(
        session: Session,
        idempotency_key: str,
    ) -> AppointmentOperation | None:
        return session.scalar(
            select(AppointmentOperation).where(
                AppointmentOperation.idempotency_key == idempotency_key,
                AppointmentOperation.operation_type == "CANCEL",
            )
        )

    def _load_duplicate(self, idempotency_key: str) -> AppointmentOperation | None:
        with self._session_factory() as session:
            return self._operation_for_key(session, idempotency_key)

    @staticmethod
    def _existing_result(
        session: Session,
        operation: AppointmentOperation,
    ) -> CancellationResult:
        appointment = session.get(Appointment, operation.appointment_id)
        if appointment is None:
            return CancellationResult(
                status="FAILED",
                message="The appointment could not be cancelled.",
            )
        return CancellationResult(
            status="ALREADY_EXECUTED",
            message="This cancellation was already completed.",
            appointment_id=appointment.id,
            appointment_reference=appointment.reference,
        )

    def _is_still_eligible(
        self,
        session: Session,
        appointment: Appointment | None,
        proposal: CancellationProposal,
    ) -> bool:
        if appointment is None:
            return False
        trusted = proposal.appointment
        customer = session.scalar(
            select(Customer).where(
                Customer.id == trusted.customer_id,
                Customer.organisation_id == trusted.organisation_id,
                Customer.phone == trusted.normalized_phone,
            )
        )
        now = self._now_factory()
        return bool(
            customer is not None
            and appointment.customer_id == customer.id
            and appointment.status in {"PENDING", "CONFIRMED"}
            and appointment.status == trusted.status
            and appointment.start_time == trusted.starts_at
            and appointment.end_time == trusted.ends_at
            and now.utcoffset() is not None
            and appointment.start_time > now
            and (proposal.expires_at is None or proposal.expires_at > now)
        )
