"""Public read-only schemas for the appointment catalog."""

from datetime import datetime

from pydantic import BaseModel


class CatalogServiceResponse(BaseModel):
    name: str
    description: str | None
    duration_minutes: int
    price: str | None


class CatalogStaffResponse(BaseModel):
    display_name: str


class CatalogAvailabilityResponse(BaseModel):
    starts_at: datetime
    ends_at: datetime
    staff_name: str
