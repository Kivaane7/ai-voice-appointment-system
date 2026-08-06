"""Read-only HTTP endpoints for receptionist catalog verification."""

from datetime import date, datetime
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db_session
from app.schemas.catalog import (
    CatalogAvailabilityResponse,
    CatalogServiceResponse,
    CatalogStaffResponse,
)
from app.services.catalog import (
    AmbiguousServiceError,
    CatalogService,
    OrganisationNotFoundError,
    ServiceNotFoundError,
)

router = APIRouter(prefix="/catalog", tags=["catalog"])


def _catalog_service(session: Session, settings: Settings) -> CatalogService:
    return CatalogService(
        session,
        organisation_slug=settings.demo_organisation_slug,
        result_limit=settings.catalog_result_limit,
    )


def _raise_catalog_http_error(exc: Exception) -> None:
    if isinstance(exc, OrganisationNotFoundError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The appointment catalog is unavailable.",
        ) from exc
    if isinstance(exc, AmbiguousServiceError):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The service name is ambiguous. Please be more specific.",
        ) from exc
    if isinstance(exc, ServiceNotFoundError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The requested active service was not found.",
        ) from exc
    raise exc


@router.get("/services", response_model=list[CatalogServiceResponse])
def list_services(
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> list[CatalogServiceResponse]:
    """List active services without exposing database identifiers."""

    try:
        services = _catalog_service(session, settings).list_services()
    except Exception as exc:
        _raise_catalog_http_error(exc)
        raise AssertionError("unreachable")
    return [CatalogServiceResponse(**service.as_dict()) for service in services]


@router.get("/staff", response_model=list[CatalogStaffResponse])
def find_staff(
    service: Annotated[str, Query(min_length=1, max_length=255)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> list[CatalogStaffResponse]:
    """List active staff assigned to one active service."""

    try:
        staff = _catalog_service(session, settings).find_staff(service)
    except Exception as exc:
        _raise_catalog_http_error(exc)
        raise AssertionError("unreachable")
    return [CatalogStaffResponse(**member.as_dict()) for member in staff]


@router.get(
    "/availability",
    response_model=list[CatalogAvailabilityResponse],
)
def find_availability(
    service: Annotated[str, Query(min_length=1, max_length=255)],
    requested_date: Annotated[date, Query(alias="date")],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
    time_of_day: Literal["morning", "afternoon", "evening"] | None = None,
) -> list[CatalogAvailabilityResponse]:
    """Return bounded future availability for one service."""

    business_today = datetime.now(
        ZoneInfo(settings.demo_business_timezone)
    ).date()
    if requested_date < business_today:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Availability can be checked only for today or a future date.",
        )
    try:
        slots = _catalog_service(session, settings).find_availability(
            service_name=service,
            requested_date=requested_date,
            time_of_day=time_of_day,
        )
    except Exception as exc:
        _raise_catalog_http_error(exc)
        raise AssertionError("unreachable")
    return [
        CatalogAvailabilityResponse(**slot.as_dict())
        for slot in slots
    ]
