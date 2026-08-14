"""Persistence models for the appointment domain."""

from __future__ import annotations

from datetime import datetime, time

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Identity,
    Integer,
    String,
    Text,
    Time,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ExcludeConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

APPOINTMENT_STATUSES = (
    "PENDING",
    "CONFIRMED",
    "COMPLETED",
    "CANCELLED",
    "NO_SHOW",
    "RESCHEDULED",
)
BLOCKING_APPOINTMENT_STATUSES = ("PENDING", "CONFIRMED")
REMINDER_CHANNELS = (
    "LOG",
    "SMS",
    "EMAIL",
)
REMINDER_STATUSES = (
    "PENDING",
    "PROCESSING",
    "SENT",
    "FAILED",
    "SKIPPED",
    "CANCELLED",
)
CALENDAR_SYNC_OPERATIONS = (
    "CREATE",
    "UPDATE",
    "CANCEL",
)
CALENDAR_SYNC_STATUSES = (
    "PENDING",
    "PROCESSING",
    "SYNCED",
    "FAILED",
    "SKIPPED",
    "CANCELLED",
)


class Location(Base):
    """A physical or virtual location for an organisation."""

    __tablename__ = "locations"
    __table_args__ = (
        UniqueConstraint(
            "organisation_id",
            "name",
            name="uq_locations_organisation_name",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    organisation_id: Mapped[int] = mapped_column(
        ForeignKey("organisations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    address: Mapped[str | None] = mapped_column(Text)
    timezone: Mapped[str] = mapped_column(String(64), nullable=False)

    is_active: Mapped[bool] = mapped_column(default=True, server_default="true", nullable=False)


class Service(Base):
    """A bookable service offered by the organisation."""

    __tablename__ = "services"
    __table_args__ = (
        UniqueConstraint(
            "organisation_id",
            "name",
            name="uq_services_organisation_name",
        ),
        CheckConstraint(
            "duration_minutes > 0",
            name="positive_duration_minutes",
        ),
        CheckConstraint(
            "price IS NULL OR price >= 0",
            name="non_negative_price",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    organisation_id: Mapped[int] = mapped_column(
        ForeignKey("organisations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    duration_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    price: Mapped[float | None] = mapped_column(Float)

    is_active: Mapped[bool] = mapped_column(default=True, server_default="true", nullable=False)


class Staff(Base):
    """A staff member who provides services."""

    __tablename__ = "staff"
    __table_args__ = (
        UniqueConstraint(
            "organisation_id",
            "name",
            name="uq_staff_organisation_name",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    organisation_id: Mapped[int] = mapped_column(
        ForeignKey("organisations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"),
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)

    is_active: Mapped[bool] = mapped_column(default=True, server_default="true", nullable=False)


class StaffService(Base):
    """Mapping of which staff can provide which services."""

    __tablename__ = "staff_services"
    __table_args__ = (
        UniqueConstraint("staff_id", "service_id", name="uq_staff_services"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    staff_id: Mapped[int] = mapped_column(
        ForeignKey("staff.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    service_id: Mapped[int] = mapped_column(
        ForeignKey("services.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )


class AvailabilityRule(Base):
    """Recurring availability schedule for staff or locations."""

    __tablename__ = "availability_rules"
    __table_args__ = (
        CheckConstraint(
            "day_of_week BETWEEN 0 AND 6",
            name="valid_day_of_week",
        ),
        CheckConstraint(
            "end_time > start_time",
            name="valid_availability_window",
        ),
        UniqueConstraint(
            "organisation_id",
            "staff_id",
            "location_id",
            "day_of_week",
            "start_time",
            "end_time",
            name="uq_availability_rule_window",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    organisation_id: Mapped[int] = mapped_column(
        ForeignKey("organisations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    staff_id: Mapped[int] = mapped_column(
        ForeignKey("staff.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    location_id: Mapped[int | None] = mapped_column(
        ForeignKey("locations.id", ondelete="CASCADE"),
        index=True,
    )
    day_of_week: Mapped[int] = mapped_column(Integer, nullable=False) # 0=Monday, 6=Sunday
    start_time: Mapped[time] = mapped_column(Time, nullable=False)
    end_time: Mapped[time] = mapped_column(Time, nullable=False)


class BlockedPeriod(Base):
    """One-off unavailabilities (holidays, leave, etc.)."""

    __tablename__ = "blocked_periods"
    __table_args__ = (
        CheckConstraint(
            "end_datetime > start_datetime",
            name="valid_blocked_period",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    organisation_id: Mapped[int] = mapped_column(
        ForeignKey("organisations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    staff_id: Mapped[int | None] = mapped_column(
        ForeignKey("staff.id", ondelete="CASCADE"),
        index=True,
    )
    start_datetime: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    end_datetime: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    reason: Mapped[str | None] = mapped_column(String(255))


class Customer(Base):
    """A customer making appointments."""

    __tablename__ = "customers"
    __table_args__ = (
        UniqueConstraint("organisation_id", "phone", name="uq_customers_phone"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    organisation_id: Mapped[int] = mapped_column(
        ForeignKey("organisations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    phone: Mapped[str] = mapped_column(String(32), nullable=False)
    email: Mapped[str | None] = mapped_column(String(255))


class Appointment(Base):
    """A scheduled appointment."""

    __tablename__ = "appointments"
    __table_args__ = (
        CheckConstraint(
            "status IN ('PENDING', 'CONFIRMED', 'COMPLETED', 'CANCELLED', 'NO_SHOW', 'RESCHEDULED')",
            name="valid_status",
        ),
        CheckConstraint(
            "end_time > start_time",
            name="valid_appointment_window",
        ),
        ExcludeConstraint(
            ("staff_id", "="),
            (text("tstzrange(start_time, end_time, '[)')"), "&&"),
            where=text("status IN ('PENDING', 'CONFIRMED')"),
            using="gist",
            name="excl_appointments_staff_active_overlap",
        ),
        UniqueConstraint(
            "booking_idempotency_key",
            name="uq_appointments_booking_idempotency_key",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    organisation_id: Mapped[int] = mapped_column(
        ForeignKey("organisations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    service_id: Mapped[int] = mapped_column(
        ForeignKey("services.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    staff_id: Mapped[int] = mapped_column(
        ForeignKey("staff.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    location_id: Mapped[int | None] = mapped_column(
        ForeignKey("locations.id", ondelete="RESTRICT"),
        index=True,
    )
    reference: Mapped[str] = mapped_column(String(32), unique=True, nullable=False)
    booking_idempotency_key: Mapped[str | None] = mapped_column(String(64))
    start_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    end_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="CONFIRMED")
    notes: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


class AppointmentOperation(Base):
    """Durable idempotency and outcome record for appointment mutations."""

    __tablename__ = "appointment_operations"
    __table_args__ = (
        CheckConstraint(
            "operation_type IN ('CANCEL', 'RESCHEDULE')",
            name="valid_appointment_operation_type",
        ),
        CheckConstraint(
            "status IN ('PENDING', 'SUCCEEDED', 'FAILED')",
            name="valid_appointment_operation_status",
        ),
        UniqueConstraint(
            "idempotency_key",
            name="uq_appointment_operations_idempotency_key",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    organisation_id: Mapped[int] = mapped_column(
        ForeignKey("organisations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    appointment_id: Mapped[int] = mapped_column(
        ForeignKey("appointments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    operation_type: Mapped[str] = mapped_column(String(32), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="PENDING",
        server_default="PENDING",
    )
    result_appointment_id: Mapped[int | None] = mapped_column(
        ForeignKey("appointments.id", ondelete="SET NULL"),
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AppointmentReminder(Base):
    """Durable tenant-scoped reminder workflow state for one appointment."""

    __tablename__ = "appointment_reminders"
    __table_args__ = (
        CheckConstraint(
            "reminder_type IN ('APPOINTMENT_START')",
            name="valid_appointment_reminder_type",
        ),
        CheckConstraint(
            "channel IN ('LOG', 'SMS', 'EMAIL')",
            name="valid_appointment_reminder_channel",
        ),
        CheckConstraint(
            "status IN ('PENDING', 'PROCESSING', 'SENT', 'FAILED', 'SKIPPED', 'CANCELLED')",
            name="valid_appointment_reminder_status",
        ),
        CheckConstraint(
            "attempt_count >= 0",
            name="non_negative_appointment_reminder_attempt_count",
        ),
        UniqueConstraint(
            "idempotency_key",
            name="uq_appointment_reminders_idempotency_key",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    organisation_id: Mapped[int] = mapped_column(
        ForeignKey("organisations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    appointment_id: Mapped[int] = mapped_column(
        ForeignKey("appointments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    reminder_type: Mapped[str] = mapped_column(String(64), nullable=False)
    channel: Mapped[str] = mapped_column(String(32), nullable=False)
    provider: Mapped[str | None] = mapped_column(String(64))
    provider_message_id: Mapped[str | None] = mapped_column(String(255))
    scheduled_for: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="PENDING",
        server_default="PENDING",
        index=True,
    )
    idempotency_key: Mapped[str] = mapped_column(String(160), nullable=False)
    attempt_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    failure_reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class CalendarSync(Base):
    """Durable tenant-scoped outbox state for calendar provider synchronization."""

    __tablename__ = "calendar_syncs"
    __table_args__ = (
        CheckConstraint(
            "provider IN ('GOOGLE')",
            name="valid_calendar_sync_provider",
        ),
        CheckConstraint(
            "operation IN ('CREATE', 'UPDATE', 'CANCEL')",
            name="valid_calendar_sync_operation",
        ),
        CheckConstraint(
            "status IN ('PENDING', 'PROCESSING', 'SYNCED', 'FAILED', 'SKIPPED', 'CANCELLED')",
            name="valid_calendar_sync_status",
        ),
        CheckConstraint(
            "attempt_count >= 0",
            name="non_negative_calendar_sync_attempt_count",
        ),
        UniqueConstraint(
            "idempotency_key",
            name="uq_calendar_syncs_idempotency_key",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    organisation_id: Mapped[int] = mapped_column(
        ForeignKey("organisations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    appointment_id: Mapped[int] = mapped_column(
        ForeignKey("appointments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    operation: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="PENDING",
        server_default="PENDING",
        index=True,
    )
    external_event_id: Mapped[str | None] = mapped_column(String(255), index=True)
    idempotency_key: Mapped[str] = mapped_column(String(180), nullable=False)
    attempt_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )
    last_error: Mapped[str | None] = mapped_column(Text)
    requested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    synced_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class AppointmentStatusHistory(Base):
    """Tracks state changes for appointments."""

    __tablename__ = "appointment_status_history"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    appointment_id: Mapped[int] = mapped_column(
        ForeignKey("appointments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


class AppointmentHold(Base):
    """Temporary lock on a slot during booking flow."""

    __tablename__ = "appointment_holds"
    __table_args__ = (
        CheckConstraint(
            "end_time > start_time",
            name="valid_hold_window",
        ),
        UniqueConstraint(
            "organisation_id",
            "session_id",
            name="uq_appointment_holds_organisation_session",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    organisation_id: Mapped[int] = mapped_column(
        ForeignKey("organisations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    staff_id: Mapped[int] = mapped_column(
        ForeignKey("staff.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    start_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    end_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False) # e.g. thread_id
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
