"""Controlled read-only tools for the appointment receptionist."""

import logging
from collections.abc import Callable
from datetime import date, datetime, timezone
from typing import Literal

from langchain_core.tools import BaseTool, tool
from sqlalchemy.orm import Session

from app.agent.booking import BookingFlowState, DisplayedServiceOption, DisplayedSlotOption
from app.services.catalog import (
    AmbiguousServiceError,
    CatalogLookupError,
    CatalogService,
    ServiceNotFoundError,
)

logger = logging.getLogger(__name__)
SessionFactory = Callable[[], Session]


class ReceptionistToolResult(dict[str, object]):
    """Public tool result with application-only checkpoint context."""

    def __init__(
        self,
        public_result: dict[str, object],
        *,
        booking_context: dict[str, object] | None = None,
    ) -> None:
        super().__init__(public_result)
        self.booking_context = booking_context


def create_readonly_receptionist_tools(
    *,
    session_factory: SessionFactory,
    organisation_slug: str,
    result_limit: int = 10,
) -> list[BaseTool]:
    """Create tools with server-owned tenant context and short-lived sessions."""

    def catalog(session: Session) -> CatalogService:
        return CatalogService(
            session,
            organisation_slug=organisation_slug,
            result_limit=result_limit,
        )

    @tool
    def list_services() -> dict[str, object]:
        """List active appointment services offered by the business."""

        try:
            with session_factory() as session:
                service_catalog = catalog(session)
                services = service_catalog.list_services()
                service_options = (
                    service_catalog.list_booking_service_options()
                    if hasattr(service_catalog, "list_booking_service_options")
                    else []
                )
        except Exception as exc:
            logger.warning(
                "receptionist_tool_failed tool=list_services error_type=%s",
                type(exc).__name__,
            )
            return {
                "status": "error",
                "message": "The service catalog could not be checked.",
            }
        if not services:
            return {
                "status": "no_results",
                "message": "No active services were found.",
                "services": [],
            }
        return ReceptionistToolResult(
            {
                "status": "ok",
                "count": len(services),
                "services": [service.as_dict() for service in services],
            },
            booking_context=(
                BookingFlowState(
                    displayed_service_options=[
                        DisplayedServiceOption(
                            ordinal=index,
                            organisation_id=service.organisation_id,
                            service_id=service.service_id,
                            service_name=service.service_name,
                            duration_minutes=service.duration_minutes,
                        )
                        for index, service in enumerate(service_options, start=1)
                    ]
                ).model_dump(mode="json")
                if service_options
                else None
            ),
        )

    @tool
    def find_staff(service_name: str) -> dict[str, object]:
        """Find active staff assigned to an active service name."""

        try:
            with session_factory() as session:
                service_catalog = catalog(session)
                selection = service_catalog.resolve_service_for_booking(
                    service_name
                )
                staff = service_catalog.find_staff(selection.service_name)
        except AmbiguousServiceError:
            return {
                "status": "clarification_required",
                "message": "The service name matched more than one service.",
            }
        except ServiceNotFoundError:
            return {
                "status": "no_results",
                "message": "No active service matched that name.",
                "staff": [],
            }
        except Exception as exc:
            logger.warning(
                "receptionist_tool_failed tool=find_staff error_type=%s",
                type(exc).__name__,
            )
            return {
                "status": "error",
                "message": "Staff information could not be checked.",
            }
        if not staff:
            return {
                "status": "no_results",
                "message": "No active staff were assigned to that service.",
                "staff": [],
            }
        discovery = BookingFlowState(
            organisation_id=selection.organisation_id,
            service_id=selection.service_id,
            service_name=selection.service_name,
        )
        return ReceptionistToolResult(
            {
                "status": "ok",
                "count": len(staff),
                "staff": [member.as_dict() for member in staff],
            },
            booking_context=discovery.model_dump(mode="json"),
        )

    @tool
    def find_availability(
        service_name: str,
        requested_date: str,
        time_of_day: Literal["morning", "afternoon", "evening"] | None = None,
    ) -> dict[str, object]:
        """Find confirmed future slots for a service and ISO date."""

        try:
            parsed_date = date.fromisoformat(requested_date)
        except ValueError:
            return {
                "status": "invalid_request",
                "message": "The date must use YYYY-MM-DD format.",
            }
        try:
            with session_factory() as session:
                service_catalog = catalog(session)
                selection = service_catalog.resolve_service_for_booking(
                    service_name
                )
                slots = service_catalog.find_availability(
                    service_name=selection.service_name,
                    requested_date=parsed_date,
                    time_of_day=time_of_day,
                )
        except AmbiguousServiceError:
            return {
                "status": "clarification_required",
                "message": "The service name matched more than one service.",
            }
        except ServiceNotFoundError:
            return {
                "status": "no_results",
                "message": "No active service matched that name.",
                "slots": [],
            }
        except CatalogLookupError:
            return {
                "status": "error",
                "message": "Availability could not be checked.",
            }
        except Exception as exc:
            logger.warning(
                "receptionist_tool_failed tool=find_availability error_type=%s",
                type(exc).__name__,
            )
            return {
                "status": "error",
                "message": "Availability could not be checked.",
            }
        generated_at = datetime.now(timezone.utc)
        displayed_options = [
            DisplayedSlotOption(
                ordinal=index,
                organisation_id=selection.organisation_id,
                service_id=selection.service_id,
                service_name=selection.service_name,
                staff_id=slot.staff_id,
                staff_name=slot.staff_name,
                location_id=slot.location_id,
                location_name=slot.location_name,
                start_time=slot.starts_at_value,
                end_time=slot.ends_at_value,
                duration_minutes=int(
                    (slot.ends_at_value - slot.starts_at_value).total_seconds()
                    // 60
                ),
                generated_at=generated_at,
            )
            for index, slot in enumerate(slots, start=1)
            if (
                slot.staff_id is not None
                and slot.starts_at_value is not None
                and slot.ends_at_value is not None
            )
        ]
        discovery = BookingFlowState(
            organisation_id=selection.organisation_id,
            service_id=selection.service_id,
            service_name=selection.service_name,
            date_preference=parsed_date,
            time_preference=time_of_day or "any",
            displayed_options=displayed_options,
        )
        if not slots:
            public_result = {
                "status": "no_results",
                "message": "No matching available slots were found.",
                "slots": [],
            }
        else:
            public_result = {
                "status": "ok",
                "count": len(slots),
                "slots": [slot.as_dict() for slot in slots],
            }
        return ReceptionistToolResult(
            public_result,
            booking_context=discovery.model_dump(mode="json"),
        )

    return [list_services, find_staff, find_availability]
