"""Provider-neutral appointment calendar synchronization outbox."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import logging
import re
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models.appointment import Appointment, CalendarSync, Customer, Location, Service, Staff
from app.db.models.tenancy import Organisation

logger = logging.getLogger(__name__)

CALENDAR_PROVIDER_GOOGLE = "GOOGLE"
CALENDAR_PROVIDER_LOG = "LOG"
CALENDAR_OPERATION_CREATE = "CREATE"
CALENDAR_OPERATION_CANCEL = "CANCEL"
ACTIVE_CALENDAR_SYNC_STATUSES = ("PENDING", "PROCESSING", "FAILED")


@dataclass(frozen=True)
class CalendarEventPayload:
    """Safe provider-neutral calendar event data."""

    event_id: str
    summary: str
    description: str
    location: str | None
    start_time: datetime
    end_time: datetime
    timezone: str


@dataclass(frozen=True)
class CalendarSyncResult:
    """Safe provider result persisted after a successful sync."""

    external_event_id: str | None = None


class CalendarAdapter:
    """Provider boundary for external calendar systems."""

    provider = CALENDAR_PROVIDER_GOOGLE

    def create_event(self, payload: CalendarEventPayload) -> CalendarSyncResult:
        raise NotImplementedError

    def cancel_event(self, external_event_id: str) -> CalendarSyncResult:
        raise NotImplementedError


class LogCalendarAdapter(CalendarAdapter):
    """Safe demo adapter that does not call an external calendar."""

    provider = CALENDAR_PROVIDER_LOG

    def create_event(self, payload: CalendarEventPayload) -> CalendarSyncResult:
        logger.info("demo_calendar_create event_id=%s summary=%s", payload.event_id, payload.summary)
        return CalendarSyncResult(external_event_id=payload.event_id)

    def cancel_event(self, external_event_id: str) -> CalendarSyncResult:
        logger.info("demo_calendar_cancel event_id=%s", external_event_id)
        return CalendarSyncResult(external_event_id=external_event_id)


class GoogleCalendarAdapter(CalendarAdapter):
    """Google Calendar API adapter with lazy optional dependency loading."""

    provider = CALENDAR_PROVIDER_GOOGLE

    def __init__(self, *, settings: Settings, service=None) -> None:
        self._settings = settings
        self._service = service

    def create_event(self, payload: CalendarEventPayload) -> CalendarSyncResult:
        service = self._service or self._build_service()
        event = {
            "id": payload.event_id,
            "summary": payload.summary,
            "description": payload.description,
            "start": {
                "dateTime": payload.start_time.isoformat(),
                "timeZone": payload.timezone,
            },
            "end": {
                "dateTime": payload.end_time.isoformat(),
                "timeZone": payload.timezone,
            },
        }
        if payload.location:
            event["location"] = payload.location
        created = (
            service.events()
            .insert(calendarId=self._settings.google_calendar_id, body=event)
            .execute()
        )
        return CalendarSyncResult(external_event_id=created.get("id", payload.event_id))

    def cancel_event(self, external_event_id: str) -> CalendarSyncResult:
        service = self._service or self._build_service()
        service.events().delete(
            calendarId=self._settings.google_calendar_id,
            eventId=external_event_id,
        ).execute()
        return CalendarSyncResult(external_event_id=external_event_id)

    def _build_service(self):
        if not self._settings.google_calendar_enabled:
            raise RuntimeError("Google Calendar is not enabled.")
        if self._settings.google_calendar_credentials_file is None:
            raise RuntimeError("Google Calendar credentials file is not configured.")
        try:
            from google.oauth2.service_account import Credentials
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise RuntimeError("Google Calendar client dependencies are not installed.") from exc

        scopes = [
            scope.strip()
            for scope in self._settings.google_calendar_scopes.split(",")
            if scope.strip()
        ]
        credentials = Credentials.from_service_account_file(
            str(self._settings.google_calendar_credentials_file),
            scopes=scopes,
        )
        return build("calendar", "v3", credentials=credentials, cache_discovery=False)


class CalendarSyncService:
    """Owns durable calendar sync requests, retries, and provider processing."""

    def __init__(
        self,
        *,
        adapter: CalendarAdapter | None = None,
        now_factory: Callable[[], datetime] | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._adapter = adapter or GoogleCalendarAdapter(settings=settings or get_settings())
        self._now_factory = now_factory or (lambda: datetime.now(timezone.utc))

    @staticmethod
    def provider_configured(settings: Settings | None = None) -> bool:
        settings = settings or get_settings()
        return bool(
            settings.google_calendar_enabled
            and settings.google_calendar_credentials_file is not None
        )

    def request_create(self, session: Session, appointment: Appointment) -> CalendarSync | None:
        if appointment.status != "CONFIRMED":
            return None
        return self._create_request(
            session,
            appointment=appointment,
            operation=CALENDAR_OPERATION_CREATE,
        )

    def request_cancel(self, session: Session, appointment: Appointment) -> CalendarSync | None:
        return self._create_request(
            session,
            appointment=appointment,
            operation=CALENDAR_OPERATION_CANCEL,
        )

    def run_pending(
        self,
        session: Session,
        *,
        organisation_id: int | None = None,
        now: datetime | None = None,
        limit: int = 100,
    ) -> dict[str, int]:
        current_time = now or self._now()
        statement = (
            select(CalendarSync)
            .where(CalendarSync.status.in_(("PENDING", "FAILED")))
            .order_by(CalendarSync.requested_at, CalendarSync.id)
            .limit(limit)
            .with_for_update(skip_locked=True)
        )
        if organisation_id is not None:
            statement = statement.where(CalendarSync.organisation_id == organisation_id)
        rows = list(session.scalars(statement).all())
        summary = {"due": len(rows), "processed": 0, "synced": 0, "failed": 0, "skipped": 0}
        for sync in rows:
            outcome = self.process(session, sync, now=current_time)
            if outcome == "SYNCED":
                summary["synced"] += 1
                summary["processed"] += 1
            elif outcome == "FAILED":
                summary["failed"] += 1
                summary["processed"] += 1
            elif outcome in {"SKIPPED", "CANCELLED"}:
                summary["skipped"] += 1
                summary["processed"] += 1
        return summary

    def process(self, session: Session, sync: CalendarSync, *, now: datetime | None = None) -> str:
        current_time = now or self._now()
        if sync.status not in {"PENDING", "FAILED"}:
            return sync.status
        sync.status = "PROCESSING"
        sync.processed_at = current_time
        session.flush()

        appointment = session.scalar(
            select(Appointment)
            .where(
                Appointment.id == sync.appointment_id,
                Appointment.organisation_id == sync.organisation_id,
            )
            .with_for_update()
        )
        if appointment is None:
            sync.status = "SKIPPED"
            sync.last_error = "Appointment no longer exists."
            session.flush()
            return sync.status

        try:
            self._ensure_adapter_matches_sync(sync)
            if sync.operation == CALENDAR_OPERATION_CREATE:
                if appointment.status != "CONFIRMED":
                    sync.status = "SKIPPED"
                    sync.last_error = "Appointment is not confirmed."
                    session.flush()
                    return sync.status
                payload = self._event_payload(session, appointment)
                result = self._adapter.create_event(payload)
                sync.external_event_id = result.external_event_id or payload.event_id
            elif sync.operation == CALENDAR_OPERATION_CANCEL:
                event_id = sync.external_event_id or self._latest_external_event_id(session, appointment)
                if not event_id:
                    sync.status = "SKIPPED"
                    sync.last_error = "No external calendar event is known for cancellation."
                    session.flush()
                    return sync.status
                result = self._adapter.cancel_event(event_id)
                sync.external_event_id = result.external_event_id or event_id
            else:
                raise RuntimeError(f"Unsupported calendar sync operation: {sync.operation}")
        except Exception as exc:
            logger.warning(
                "calendar_sync_failed sync_id=%s provider=%s operation=%s error_type=%s",
                sync.id,
                sync.provider,
                sync.operation,
                type(exc).__name__,
            )
            sync.status = "FAILED"
            sync.attempt_count += 1
            sync.last_error = self._safe_error(exc)
            session.flush()
            return sync.status

        sync.status = "SYNCED"
        sync.attempt_count += 1
        sync.last_error = None
        sync.synced_at = current_time
        session.flush()
        return sync.status

    def _create_request(
        self,
        session: Session,
        *,
        appointment: Appointment,
        operation: str,
    ) -> CalendarSync:
        key = self._idempotency_key(appointment.id, operation=operation)
        existing = session.scalar(select(CalendarSync).where(CalendarSync.idempotency_key == key))
        if existing is not None:
            return existing
        sync = CalendarSync(
            organisation_id=appointment.organisation_id,
            appointment_id=appointment.id,
            provider=CALENDAR_PROVIDER_GOOGLE,
            operation=operation,
            status="PENDING",
            external_event_id=self._latest_external_event_id(session, appointment)
            if operation == CALENDAR_OPERATION_CANCEL
            else None,
            idempotency_key=key,
            requested_at=self._now(),
        )
        session.add(sync)
        session.flush()
        return sync

    def _event_payload(self, session: Session, appointment: Appointment) -> CalendarEventPayload:
        organisation = session.get(Organisation, appointment.organisation_id)
        service = session.get(Service, appointment.service_id)
        staff = session.get(Staff, appointment.staff_id)
        location = (
            session.get(Location, appointment.location_id)
            if appointment.location_id is not None
            else None
        )
        if organisation is None or service is None or staff is None:
            raise RuntimeError("Calendar event cannot be built from incomplete appointment data.")
        timezone_name = organisation.timezone
        timezone_info = ZoneInfo(timezone_name)
        location_name = location.name if location is not None else None
        return CalendarEventPayload(
            event_id=self._event_id(appointment),
            summary=f"{service.name} - {appointment.reference}",
            description=(
                "Techorin appointment sync.\n"
                f"Reference: {appointment.reference}\n"
                f"Service: {service.name}\n"
                f"Staff: {staff.name}\n"
                "PostgreSQL appointment record remains authoritative."
            ),
            location=location_name,
            start_time=appointment.start_time.astimezone(timezone_info),
            end_time=appointment.end_time.astimezone(timezone_info),
            timezone=timezone_name,
        )

    @staticmethod
    def _latest_external_event_id(session: Session, appointment: Appointment) -> str | None:
        return session.scalar(
            select(CalendarSync.external_event_id)
            .where(
                CalendarSync.organisation_id == appointment.organisation_id,
                CalendarSync.appointment_id == appointment.id,
                CalendarSync.operation == CALENDAR_OPERATION_CREATE,
                CalendarSync.status == "SYNCED",
                CalendarSync.external_event_id.is_not(None),
            )
            .order_by(CalendarSync.synced_at.desc(), CalendarSync.id.desc())
            .limit(1)
        )

    @staticmethod
    def _idempotency_key(appointment_id: int, *, operation: str) -> str:
        return f"calendar:{appointment_id}:GOOGLE:{operation}"

    @staticmethod
    def _event_id(appointment: Appointment) -> str:
        digest = hashlib.sha1(f"techorin-{appointment.id}-{appointment.reference}".encode()).hexdigest()[:24]
        return re.sub(r"[^a-z0-9]", "", f"apt{digest}")[:32]

    @staticmethod
    def _safe_error(exc: Exception) -> str:
        return (str(exc).strip() or type(exc).__name__)[:500]

    def _now(self) -> datetime:
        now = self._now_factory()
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("CalendarSyncService clock must return timezone-aware datetimes.")
        return now

    def _ensure_adapter_matches_sync(self, sync: CalendarSync) -> None:
        adapter_provider = getattr(self._adapter, "provider", None)
        if sync.provider == CALENDAR_PROVIDER_GOOGLE and adapter_provider != CALENDAR_PROVIDER_GOOGLE:
            raise RuntimeError(
                "Google Calendar sync requires a configured Google Calendar adapter."
            )
