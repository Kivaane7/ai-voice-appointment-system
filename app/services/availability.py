"""Deterministic, tenant-scoped availability calculation."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.db.models.appointment import (
    Appointment,
    AppointmentHold,
    AvailabilityRule,
    BlockedPeriod,
    Location,
    Service,
    Staff,
    StaffService,
)
from app.db.models.tenancy import Organisation


class AvailabilityConfigurationError(RuntimeError):
    """Raised when an organisation has an unusable timezone."""


@dataclass(frozen=True)
class AvailableSlot:
    """Customer-safe information for one available slot."""

    starts_at: datetime
    ends_at: datetime
    staff_id: int
    staff_name: str
    location_id: int | None
    location_name: str | None


def _overlaps(
    candidate_start: datetime,
    candidate_end: datetime,
    occupied_start: datetime,
    occupied_end: datetime,
) -> bool:
    return candidate_start < occupied_end and candidate_end > occupied_start


def _round_up_to_half_hour(value: datetime) -> datetime:
    """Round a timezone-aware datetime to the next half-hour boundary."""

    normalized = value.replace(second=0, microsecond=0)
    remainder = normalized.minute % 30
    if remainder:
        normalized += timedelta(minutes=30 - remainder)
    elif value.second or value.microsecond:
        normalized += timedelta(minutes=30)
    return normalized


class AvailabilityService:
    """Calculate future slots without mutating appointment data."""

    def __init__(
        self,
        session: Session,
        organisation_id: int,
        *,
        now_factory: Callable[[], datetime] | None = None,
    ) -> None:
        self._session = session
        self._organisation_id = organisation_id
        self._now_factory = now_factory or (lambda: datetime.now(timezone.utc))

    def _organisation_timezone(self) -> ZoneInfo:
        timezone_name = self._session.scalar(
            select(Organisation.timezone).where(
                Organisation.id == self._organisation_id
            )
        )
        if not timezone_name:
            raise AvailabilityConfigurationError(
                "The organisation timezone is unavailable."
            )
        try:
            return ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError as exc:
            raise AvailabilityConfigurationError(
                "The organisation timezone is invalid."
            ) from exc

    def get_available_slots(
        self,
        *,
        service_id: int,
        requested_date: date,
        staff_id: int | None = None,
        exclude_appointment_id: int | None = None,
        limit: int = 20,
    ) -> list[AvailableSlot]:
        """Return ordered future slots for one active tenant service."""

        bounded_limit = max(1, min(limit, 50))
        business_timezone = self._organisation_timezone()
        now_source = self._now_factory()
        now = now_source.astimezone(business_timezone)
        if requested_date < now.date():
            return []

        service = self._session.scalar(
            select(Service).where(
                Service.id == service_id,
                Service.organisation_id == self._organisation_id,
                Service.is_active.is_(True),
            )
        )
        if service is None:
            return []

        eligible_staff_query = (
            select(Staff.id, Staff.name)
            .join(StaffService, StaffService.staff_id == Staff.id)
            .where(
                Staff.organisation_id == self._organisation_id,
                Staff.is_active.is_(True),
                StaffService.service_id == service_id,
            )
            .order_by(Staff.name, Staff.id)
        )
        if staff_id is not None:
            eligible_staff_query = eligible_staff_query.where(
                Staff.id == staff_id
            )
        eligible_staff = self._session.execute(eligible_staff_query).all()
        staff_names = {row.id: row.name for row in eligible_staff}
        if not staff_names:
            return []

        rules = self._session.scalars(
            select(AvailabilityRule)
            .where(
                AvailabilityRule.organisation_id == self._organisation_id,
                AvailabilityRule.staff_id.in_(staff_names),
                AvailabilityRule.day_of_week == requested_date.weekday(),
            )
            .order_by(
                AvailabilityRule.start_time,
                AvailabilityRule.staff_id,
            )
        ).all()
        if not rules:
            return []
        location_ids = {
            rule.location_id for rule in rules if rule.location_id is not None
        }
        location_names = dict(
            self._session.execute(
                select(Location.id, Location.name).where(
                    Location.organisation_id == self._organisation_id,
                    Location.id.in_(location_ids),
                    Location.is_active.is_(True),
                )
            ).all()
        ) if location_ids else {}

        start_of_day = datetime.combine(
            requested_date,
            time.min,
            tzinfo=business_timezone,
        )
        end_of_day = start_of_day + timedelta(days=1)

        appointments_query = select(Appointment).where(
                Appointment.organisation_id == self._organisation_id,
                Appointment.staff_id.in_(staff_names),
                Appointment.status.in_(("PENDING", "CONFIRMED")),
                Appointment.start_time < end_of_day,
                Appointment.end_time > start_of_day,
            )
        if exclude_appointment_id is not None:
            appointments_query = appointments_query.where(
                Appointment.id != exclude_appointment_id
            )
        appointments = self._session.scalars(appointments_query).all()
        holds = self._session.scalars(
            select(AppointmentHold).where(
                AppointmentHold.organisation_id == self._organisation_id,
                AppointmentHold.staff_id.in_(staff_names),
                AppointmentHold.expires_at > now_source,
                AppointmentHold.start_time < end_of_day,
                AppointmentHold.end_time > start_of_day,
            )
        ).all()
        blocked_periods = self._session.scalars(
            select(BlockedPeriod).where(
                BlockedPeriod.organisation_id == self._organisation_id,
                or_(
                    BlockedPeriod.staff_id.is_(None),
                    BlockedPeriod.staff_id.in_(staff_names),
                ),
                BlockedPeriod.start_datetime < end_of_day,
                BlockedPeriod.end_datetime > start_of_day,
            )
        ).all()

        duration = timedelta(minutes=service.duration_minutes)
        available: list[AvailableSlot] = []
        for rule in rules:
            current = datetime.combine(
                requested_date,
                rule.start_time,
                tzinfo=business_timezone,
            )
            rule_end = datetime.combine(
                requested_date,
                rule.end_time,
                tzinfo=business_timezone,
            )
            if current < now:
                current = _round_up_to_half_hour(now)

            while current + duration <= rule_end:
                slot_end = current + duration
                occupied = any(
                    appointment.staff_id == rule.staff_id
                    and _overlaps(
                        current,
                        slot_end,
                        appointment.start_time,
                        appointment.end_time,
                    )
                    for appointment in appointments
                )
                occupied = occupied or any(
                    hold.staff_id == rule.staff_id
                    and _overlaps(
                        current,
                        slot_end,
                        hold.start_time,
                        hold.end_time,
                    )
                    for hold in holds
                )
                occupied = occupied or any(
                    block.staff_id in (None, rule.staff_id)
                    and _overlaps(
                        current,
                        slot_end,
                        block.start_datetime,
                        block.end_datetime,
                    )
                    for block in blocked_periods
                )
                if not occupied:
                    available.append(
                        AvailableSlot(
                            starts_at=current,
                            ends_at=slot_end,
                            staff_id=rule.staff_id,
                            staff_name=staff_names[rule.staff_id],
                            location_id=rule.location_id,
                            location_name=location_names.get(rule.location_id),
                        )
                    )
                current += timedelta(minutes=30)

        available.sort(key=lambda slot: (slot.starts_at, slot.staff_name))
        return available[:bounded_limit]
