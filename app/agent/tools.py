"""Controlled read-only tools for the appointment receptionist."""

import logging
from collections.abc import Callable
from datetime import date
from typing import Literal

from langchain_core.tools import BaseTool, tool
from sqlalchemy.orm import Session

from app.services.catalog import (
    AmbiguousServiceError,
    CatalogLookupError,
    CatalogService,
    ServiceNotFoundError,
)

logger = logging.getLogger(__name__)
SessionFactory = Callable[[], Session]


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
                services = catalog(session).list_services()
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
        return {
            "status": "ok",
            "count": len(services),
            "services": [service.as_dict() for service in services],
        }

    @tool
    def find_staff(service_name: str) -> dict[str, object]:
        """Find active staff assigned to an active service name."""

        try:
            with session_factory() as session:
                staff = catalog(session).find_staff(service_name)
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
        return {
            "status": "ok",
            "count": len(staff),
            "staff": [member.as_dict() for member in staff],
        }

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
                slots = catalog(session).find_availability(
                    service_name=service_name,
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
        if not slots:
            return {
                "status": "no_results",
                "message": "No matching available slots were found.",
                "slots": [],
            }
        return {
            "status": "ok",
            "count": len(slots),
            "slots": [slot.as_dict() for slot in slots],
        }

    return [list_services, find_staff, find_availability]
