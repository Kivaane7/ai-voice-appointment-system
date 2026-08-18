"""Durable appointment reminder workflow and safe trigger processing."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models.appointment import Appointment, AppointmentReminder, Customer
from app.services.notifications import (
    LogNotificationDeliveryAdapter,
    NotificationDeliveryResult,
    NotificationPayload,
    SmtpEmailNotificationAdapter,
    TwilioSmsNotificationAdapter,
)

logger = logging.getLogger(__name__)

REMINDER_TYPE_APPOINTMENT_START = "APPOINTMENT_START"
REMINDER_CHANNEL_LOG = "LOG"
ACTIVE_REMINDER_STATUSES = ("PENDING", "PROCESSING")


@dataclass(frozen=True)
class ReminderDelivery:
    """Safe delivery payload passed to adapters."""

    reminder_id: int
    organisation_id: int
    appointment_id: int
    appointment_reference: str
    scheduled_for: datetime
    appointment_start: datetime
    channel: str
    reminder_type: str
    recipient_phone: str | None = None
    recipient_email: str | None = None


class ReminderDeliveryAdapter:
    """Delivery boundary for reminder notifications."""

    def deliver(self, delivery: ReminderDelivery) -> NotificationDeliveryResult | None:
        raise NotImplementedError


class LogReminderDeliveryAdapter(ReminderDeliveryAdapter):
    """Demo adapter that logs reminder delivery without sending messages."""

    def __init__(self) -> None:
        self._adapter = LogNotificationDeliveryAdapter()

    @staticmethod
    def _notification_payload(delivery: ReminderDelivery) -> NotificationPayload:
        return NotificationPayload(
            notification_id=delivery.reminder_id,
            organisation_id=delivery.organisation_id,
            appointment_id=delivery.appointment_id,
            appointment_reference=delivery.appointment_reference,
            channel=delivery.channel,
            notification_type=delivery.reminder_type,
            subject="Appointment reminder",
            body=(
                "Reminder: appointment "
                f"{delivery.appointment_reference} starts at "
                f"{delivery.appointment_start.isoformat()}."
            ),
            recipient_phone=delivery.recipient_phone,
            recipient_email=delivery.recipient_email,
        )

    def deliver(self, delivery: ReminderDelivery) -> NotificationDeliveryResult:
        return self._adapter.deliver(self._notification_payload(delivery))


class ChannelBasedReminderDeliveryAdapter(ReminderDeliveryAdapter):
    """Route reminder channels to the correct existing provider adapter."""

    def __init__(self, *, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._log_adapter = LogReminderDeliveryAdapter()
        self._email_adapter = SmtpEmailNotificationAdapter(settings=self._settings)
        self._sms_adapter = TwilioSmsNotificationAdapter(settings=self._settings)

    @staticmethod
    def _notification_payload(delivery: ReminderDelivery) -> NotificationPayload:
        return NotificationPayload(
            notification_id=delivery.reminder_id,
            organisation_id=delivery.organisation_id,
            appointment_id=delivery.appointment_id,
            appointment_reference=delivery.appointment_reference,
            channel=delivery.channel,
            notification_type=delivery.reminder_type,
            subject="Appointment reminder",
            body=(
                "Reminder: appointment "
                f"{delivery.appointment_reference} starts at "
                f"{delivery.appointment_start.isoformat()}."
            ),
            recipient_phone=delivery.recipient_phone,
            recipient_email=delivery.recipient_email,
        )

    def deliver(self, delivery: ReminderDelivery) -> NotificationDeliveryResult:
        channel = str(delivery.channel).upper()
        if channel == "LOG":
            return self._log_adapter.deliver(delivery)
        if channel == "EMAIL":
            return self._email_adapter.deliver(self._notification_payload(delivery))
        if channel == "SMS":
            return self._sms_adapter.deliver(self._notification_payload(delivery))
        raise ValueError(f"Unsupported reminder delivery channel: {delivery.channel}")


@dataclass(frozen=True)
class ReminderRunSummary:
    due: int = 0
    processed: int = 0
    sent: int = 0
    skipped: int = 0
    failed: int = 0


class ReminderService:
    """Authoritative reminder creation, invalidation, and trigger processing."""

    def __init__(
        self,
        *,
        delivery_adapter: ReminderDeliveryAdapter | None = None,
        now_factory: Callable[[], datetime] | None = None,
        lead_time: timedelta | None = None,
    ) -> None:
        self._delivery_adapter = delivery_adapter or ChannelBasedReminderDeliveryAdapter()
        self._now_factory = now_factory or (lambda: datetime.now(timezone.utc))
        self._lead_time = lead_time

    @property
    def lead_time(self) -> timedelta:
        if self._lead_time is not None:
            return self._lead_time
        return timedelta(hours=get_settings().reminder_lead_time_hours)

    def create_for_appointment(
        self,
        session: Session,
        appointment: Appointment,
        *,
        reminder_type: str = REMINDER_TYPE_APPOINTMENT_START,
        channel: str = REMINDER_CHANNEL_LOG,
    ) -> AppointmentReminder | None:
        """Create one durable reminder for an eligible confirmed future appointment."""

        now = self._now()
        if appointment.status != "CONFIRMED" or appointment.start_time <= now:
            return None

        idempotency_key = self._idempotency_key(
            appointment.id,
            reminder_type=reminder_type,
            channel=channel,
        )
        existing = self._reminder_for_key(session, idempotency_key)
        if existing is not None:
            return existing

        scheduled_for = appointment.start_time - self.lead_time
        status = "PENDING"
        failure_reason = None
        if scheduled_for <= now:
            status = "SKIPPED"
            failure_reason = "Reminder scheduled time is already in the past."

        reminder = AppointmentReminder(
            organisation_id=appointment.organisation_id,
            appointment_id=appointment.id,
            reminder_type=reminder_type,
            channel=channel,
            scheduled_for=scheduled_for,
            status=status,
            idempotency_key=idempotency_key,
            failure_reason=failure_reason,
        )
        session.add(reminder)
        session.flush()
        return reminder

    def invalidate_for_appointment(
        self,
        session: Session,
        *,
        organisation_id: int,
        appointment_id: int,
        status: str = "CANCELLED",
        reason: str,
    ) -> int:
        """Invalidate future active reminders for an appointment."""

        now = self._now()
        reminders = session.scalars(
            select(AppointmentReminder)
            .where(
                AppointmentReminder.organisation_id == organisation_id,
                AppointmentReminder.appointment_id == appointment_id,
                AppointmentReminder.status.in_(ACTIVE_REMINDER_STATUSES),
            )
            .with_for_update()
        ).all()
        for reminder in reminders:
            reminder.status = status
            reminder.processed_at = now
            reminder.failure_reason = reason
        return len(reminders)

    def run_due(
        self,
        session: Session,
        *,
        organisation_id: int | None = None,
        now: datetime | None = None,
        limit: int = 100,
    ) -> ReminderRunSummary:
        """Process due reminders using DB-backed state and row locks."""

        current_time = now or self._now()
        statement = (
            select(AppointmentReminder)
            .where(
                AppointmentReminder.status == "PENDING",
                AppointmentReminder.scheduled_for <= current_time,
            )
            .order_by(AppointmentReminder.scheduled_for, AppointmentReminder.id)
            .limit(limit)
            .with_for_update(skip_locked=True)
        )
        if organisation_id is not None:
            statement = statement.where(
                AppointmentReminder.organisation_id == organisation_id
            )
        reminders = list(session.scalars(statement).all())
        due = len(reminders)
        sent = skipped = failed = 0
        for reminder in reminders:
            outcome = self.process_reminder(
                session,
                reminder,
                now=current_time,
            )
            if outcome == "SENT":
                sent += 1
            elif outcome in {"SKIPPED", "CANCELLED"}:
                skipped += 1
            elif outcome == "FAILED":
                failed += 1
        return ReminderRunSummary(
            due=due,
            processed=sent + skipped + failed,
            sent=sent,
            skipped=skipped,
            failed=failed,
        )

    def process_reminder(
        self,
        session: Session,
        reminder: AppointmentReminder,
        *,
        now: datetime | None = None,
    ) -> str:
        """Revalidate, deliver, and persist the final reminder state."""

        current_time = now or self._now()
        if reminder.status != "PENDING":
            return reminder.status

        reminder.status = "PROCESSING"
        reminder.processed_at = current_time
        session.flush()

        appointment = session.scalar(
            select(Appointment)
            .where(
                Appointment.id == reminder.appointment_id,
                Appointment.organisation_id == reminder.organisation_id,
            )
            .with_for_update()
        )
        if not self._appointment_is_eligible(appointment, current_time):
            reminder.status = (
                "CANCELLED"
                if appointment is not None
                and appointment.status in {"CANCELLED", "RESCHEDULED"}
                else "SKIPPED"
            )
            reminder.failure_reason = "Appointment is no longer eligible for reminder delivery."
            session.flush()
            return reminder.status

        try:
            reminder.attempt_count += 1
            customer = session.scalar(
                select(Customer).where(
                    Customer.id == appointment.customer_id,
                    Customer.organisation_id == appointment.organisation_id,
                )
            )
            result = self._delivery_adapter.deliver(
                ReminderDelivery(
                    reminder_id=reminder.id,
                    organisation_id=reminder.organisation_id,
                    appointment_id=reminder.appointment_id,
                    appointment_reference=appointment.reference,
                    scheduled_for=reminder.scheduled_for,
                    appointment_start=appointment.start_time,
                    channel=reminder.channel,
                    reminder_type=reminder.reminder_type,
                    recipient_phone=customer.phone if customer is not None else None,
                    recipient_email=customer.email if customer is not None else None,
                )
            )
        except Exception as exc:
            logger.warning(
                "reminder_delivery_failed reminder_id=%s error_type=%s",
                reminder.id,
                type(exc).__name__,
            )
            reminder.status = "FAILED"
            reminder.failure_reason = self._safe_failure_reason(exc)
            session.flush()
            return "FAILED"

        reminder.status = "SENT"
        reminder.sent_at = current_time
        reminder.failure_reason = None
        if result is not None:
            reminder.provider = result.provider
            reminder.provider_message_id = result.provider_message_id
        session.flush()
        return "SENT"

    @staticmethod
    def due_count(
        session: Session,
        *,
        organisation_id: int | None = None,
        now: datetime | None = None,
    ) -> int:
        current_time = now or datetime.now(timezone.utc)
        statement = select(AppointmentReminder).where(
            AppointmentReminder.status == "PENDING",
            AppointmentReminder.scheduled_for <= current_time,
        )
        if organisation_id is not None:
            statement = statement.where(
                AppointmentReminder.organisation_id == organisation_id
            )
        return len(session.scalars(statement).all())

    @staticmethod
    def _reminder_for_key(
        session: Session,
        idempotency_key: str,
    ) -> AppointmentReminder | None:
        return session.scalar(
            select(AppointmentReminder).where(
                AppointmentReminder.idempotency_key == idempotency_key
            )
        )

    @staticmethod
    def _idempotency_key(
        appointment_id: int,
        *,
        reminder_type: str,
        channel: str,
    ) -> str:
        return f"appointment:{appointment_id}:{reminder_type}:{channel}"

    @staticmethod
    def _appointment_is_eligible(
        appointment: Appointment | None,
        now: datetime,
    ) -> bool:
        return bool(
            appointment is not None
            and appointment.status == "CONFIRMED"
            and appointment.start_time > now
        )

    @staticmethod
    def _safe_failure_reason(exc: Exception) -> str:
        text = str(exc).strip() or type(exc).__name__
        return text[:500]

    def _now(self) -> datetime:
        now = self._now_factory()
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("ReminderService clock must return timezone-aware datetimes.")
        return now
