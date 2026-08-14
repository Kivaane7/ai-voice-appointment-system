"""Tenant-scoped read-only appointment catalog services."""

from dataclasses import asdict, dataclass
from datetime import date, datetime, time
from difflib import SequenceMatcher
import re
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models.appointment import Service, Staff, StaffService
from app.db.models.tenancy import Organisation
from app.services.availability import AvailabilityService

TimeOfDay = Literal["morning", "afternoon", "evening"]


class CatalogLookupError(RuntimeError):
    """Base class for safe catalog lookup errors."""


class OrganisationNotFoundError(CatalogLookupError):
    """Raised when the configured demo organisation is unavailable."""


class ServiceNotFoundError(CatalogLookupError):
    """Raised when no active service matches a customer term."""


class AmbiguousServiceError(CatalogLookupError):
    """Raised when a partial service term has multiple active matches."""


@dataclass(frozen=True)
class ServiceSummary:
    name: str
    description: str | None
    duration_minutes: int
    price: str | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class StaffSummary:
    display_name: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class AvailabilitySummary:
    starts_at: str
    ends_at: str
    staff_name: str
    organisation_id: int | None = None
    service_id: int | None = None
    service_name: str | None = None
    staff_id: int | None = None
    location_id: int | None = None
    location_name: str | None = None
    starts_at_value: datetime | None = None
    ends_at_value: datetime | None = None

    def as_dict(self) -> dict[str, object]:
        # Internal identifiers support application-owned booking continuity,
        # but they must never be returned to the customer or the model.
        return {
            "starts_at": self.starts_at,
            "ends_at": self.ends_at,
            "staff_name": self.staff_name,
        }


@dataclass(frozen=True)
class BookingServiceSelection:
    """Trusted internal service identity used to prepare booking state."""

    organisation_id: int
    service_id: int
    service_name: str
    duration_minutes: int


class CatalogService:
    """Read active services, assigned staff, and confirmed availability."""

    def __init__(
        self,
        session: Session,
        *,
        organisation_slug: str,
        result_limit: int = 10,
    ) -> None:
        self._session = session
        self._organisation_slug = organisation_slug.strip().lower()
        self._result_limit = max(1, min(result_limit, 50))

    def _organisation(self) -> Organisation:
        organisation = self._session.scalar(
            select(Organisation).where(
                func.lower(Organisation.slug) == self._organisation_slug
            )
        )
        if organisation is None:
            raise OrganisationNotFoundError(
                "The configured appointment business was not found."
            )
        return organisation

    def list_services(self) -> list[ServiceSummary]:
        organisation = self._organisation()
        services = self._session.scalars(
            select(Service)
            .where(
                Service.organisation_id == organisation.id,
                Service.is_active.is_(True),
            )
            .order_by(Service.name, Service.id)
            .limit(self._result_limit)
        ).all()
        return [
            ServiceSummary(
                name=service.name,
                description=service.description,
                duration_minutes=service.duration_minutes,
                price=(
                    f"{service.price:.2f}"
                    if service.price is not None
                    else None
                ),
            )
            for service in services
        ]

    def list_booking_service_options(self) -> list[BookingServiceSelection]:
        """Return active services with trusted IDs in display order."""

        organisation = self._organisation()
        services = self._session.scalars(
            select(Service)
            .where(
                Service.organisation_id == organisation.id,
                Service.is_active.is_(True),
            )
            .order_by(Service.name, Service.id)
            .limit(self._result_limit)
        ).all()
        return [
            BookingServiceSelection(
                organisation_id=organisation.id,
                service_id=service.id,
                service_name=service.name,
                duration_minutes=service.duration_minutes,
            )
            for service in services
        ]

    def _resolve_service(self, term: str) -> tuple[Organisation, Service]:
        normalized = term.strip()
        if not normalized:
            raise ServiceNotFoundError("A service name is required.")

        organisation = self._organisation()
        base_query = select(Service).where(
            Service.organisation_id == organisation.id,
            Service.is_active.is_(True),
        )
        exact = self._session.scalar(
            base_query.where(func.lower(Service.name) == normalized.lower())
        )
        if exact is not None:
            return organisation, exact

        services = self._session.scalars(
            base_query.order_by(Service.name, Service.id)
        ).all()
        normalized_term = self._normalize_service_name(normalized)
        if not normalized_term:
            raise ServiceNotFoundError(
                "No active service matched the requested name."
            )

        normalized_exact = [
            service
            for service in services
            if self._normalize_service_name(service.name) == normalized_term
        ]
        if len(normalized_exact) == 1:
            return organisation, normalized_exact[0]

        partial = [
            service
            for service in services
            if normalized_term in self._normalize_service_name(service.name)
        ]
        if len(partial) == 1:
            return organisation, partial[0]
        if len(partial) > 1 or len(normalized_exact) > 1:
            raise AmbiguousServiceError(
                "More than one active service matched the requested name."
            )

        scored = sorted(
            (
                (
                    SequenceMatcher(
                        None,
                        normalized_term,
                        self._normalize_service_name(service.name),
                    ).ratio(),
                    service,
                )
                for service in services
            ),
            key=lambda item: (item[0], item[1].name.casefold(), item[1].id),
        )
        scored.reverse()
        if not scored or scored[0][0] < 0.84:
            raise ServiceNotFoundError(
                "No active service matched the requested name."
            )
        if len(scored) > 1 and scored[1][0] >= 0.80:
            if scored[0][0] - scored[1][0] < 0.08:
                raise AmbiguousServiceError(
                    "More than one active service matched the requested name."
                )
        return organisation, scored[0][1]

    @staticmethod
    def _normalize_service_name(value: str) -> str:
        """Normalize customer service wording without inventing aliases."""

        aliases = {
            "consult": "consultation",
            "consultancy": "consultation",
            "cnsultancy": "consultation",
            "consultant": "consultation",
            "consultatnt": "consultation",
            "consulttion": "consultation",
        }
        tokens = re.findall(r"[a-z0-9]+", value.casefold())
        return " ".join(aliases.get(token, token) for token in tokens)

    def find_staff(self, service_name: str) -> list[StaffSummary]:
        organisation, service = self._resolve_service(service_name)
        staff = self._session.scalars(
            select(Staff)
            .join(StaffService, StaffService.staff_id == Staff.id)
            .where(
                Staff.organisation_id == organisation.id,
                Staff.is_active.is_(True),
                StaffService.service_id == service.id,
            )
            .order_by(Staff.name, Staff.id)
            .limit(self._result_limit)
        ).all()
        return [StaffSummary(display_name=member.name) for member in staff]

    def resolve_service_for_booking(
        self,
        service_name: str,
    ) -> BookingServiceSelection:
        """Resolve one active service to server-owned booking identifiers."""

        organisation, service = self._resolve_service(service_name)
        return BookingServiceSelection(
            organisation_id=organisation.id,
            service_id=service.id,
            service_name=service.name,
            duration_minutes=service.duration_minutes,
        )

    def find_availability(
        self,
        *,
        service_name: str,
        requested_date: date,
        time_of_day: TimeOfDay | None = None,
    ) -> list[AvailabilitySummary]:
        organisation, service = self._resolve_service(service_name)
        slots = AvailabilityService(
            self._session,
            organisation.id,
        ).get_available_slots(
            service_id=service.id,
            requested_date=requested_date,
            limit=self._result_limit * 3,
        )

        windows: dict[TimeOfDay, tuple[time, time]] = {
            "morning": (time(0, 0), time(12, 0)),
            "afternoon": (time(12, 0), time(17, 0)),
            "evening": (time(17, 0), time(23, 59, 59)),
        }
        if time_of_day is not None:
            window_start, window_end = windows[time_of_day]
            slots = [
                slot
                for slot in slots
                if window_start <= slot.starts_at.timetz().replace(tzinfo=None)
                < window_end
            ]

        return [
            AvailabilitySummary(
                starts_at=slot.starts_at.isoformat(),
                ends_at=slot.ends_at.isoformat(),
                staff_name=slot.staff_name,
                organisation_id=organisation.id,
                service_id=service.id,
                service_name=service.name,
                staff_id=slot.staff_id,
                location_id=slot.location_id,
                location_name=slot.location_name,
                starts_at_value=slot.starts_at,
                ends_at_value=slot.ends_at,
            )
            for slot in slots[: self._result_limit]
        ]
