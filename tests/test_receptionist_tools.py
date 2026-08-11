"""Unit tests for sanitized, tenant-bound receptionist tools."""

from contextlib import contextmanager
from datetime import datetime

from app.agent import tools as tools_module
from app.services.catalog import (
    AmbiguousServiceError,
    AvailabilitySummary,
    BookingServiceSelection,
    ServiceSummary,
    StaffSummary,
)


class FakeCatalogService:
    fail = False
    ambiguous = False

    def __init__(self, session, *, organisation_slug, result_limit):
        assert session == "session"
        assert organisation_slug == "techorin-demo"
        assert result_limit == 5

    def list_services(self):
        if self.fail:
            raise RuntimeError("internal database failure marker")
        return [
            ServiceSummary(
                name="Initial Consultation",
                description="First discussion",
                duration_minutes=60,
                price=None,
            )
        ]

    def find_staff(self, service_name):
        if self.ambiguous:
            raise AmbiguousServiceError("internal details")
        return [StaffSummary(display_name="Asha Perera")]

    def resolve_service_for_booking(self, service_name):
        if self.ambiguous:
            raise AmbiguousServiceError("internal details")
        return BookingServiceSelection(
            organisation_id=1,
            service_id=2,
            service_name="Initial Consultation",
            duration_minutes=60,
        )

    def find_availability(self, **kwargs):
        return [
            AvailabilitySummary(
                starts_at="2026-08-06T13:00:00+05:30",
                ends_at="2026-08-06T14:00:00+05:30",
                staff_name="Asha Perera",
                organisation_id=1,
                service_id=2,
                service_name="Initial Consultation",
                staff_id=3,
                starts_at_value=datetime.fromisoformat(
                    "2026-08-06T13:00:00+05:30"
                ),
                ends_at_value=datetime.fromisoformat(
                    "2026-08-06T14:00:00+05:30"
                ),
            )
        ]


@contextmanager
def fake_session_factory():
    yield "session"


def make_tools(monkeypatch):
    monkeypatch.setattr(tools_module, "CatalogService", FakeCatalogService)
    created = tools_module.create_readonly_receptionist_tools(
        session_factory=fake_session_factory,
        organisation_slug="techorin-demo",
        result_limit=5,
    )
    return {item.name: item for item in created}


def test_tools_return_structured_customer_safe_results(monkeypatch) -> None:
    FakeCatalogService.fail = False
    FakeCatalogService.ambiguous = False
    tools = make_tools(monkeypatch)

    services = tools["list_services"].invoke({})
    staff = tools["find_staff"].invoke(
        {"service_name": "Initial Consultation"}
    )
    slots = tools["find_availability"].invoke(
        {
            "service_name": "Initial Consultation",
            "requested_date": "2026-08-06",
            "time_of_day": "afternoon",
        }
    )

    assert services["services"][0]["name"] == "Initial Consultation"
    assert "id" not in services["services"][0]
    assert staff == {
        "status": "ok",
        "count": 1,
        "staff": [{"display_name": "Asha Perera"}],
    }
    assert slots["slots"][0]["staff_name"] == "Asha Perera"
    assert "organisation_id" not in str(slots)
    assert slots.booking_context is not None
    assert slots.booking_context["displayed_options"][0]["staff_id"] == 3


def test_tool_errors_and_ambiguity_are_sanitized(monkeypatch) -> None:
    tools = make_tools(monkeypatch)

    FakeCatalogService.fail = True
    failed = tools["list_services"].invoke({})
    assert failed == {
        "status": "error",
        "message": "The service catalog could not be checked.",
    }
    assert "marker" not in str(failed)

    FakeCatalogService.fail = False
    FakeCatalogService.ambiguous = True
    ambiguous = tools["find_staff"].invoke({"service_name": "Consult"})
    assert ambiguous["status"] == "clarification_required"
    assert "internal" not in str(ambiguous)


def test_availability_tool_rejects_malformed_date(monkeypatch) -> None:
    tools = make_tools(monkeypatch)

    result = tools["find_availability"].invoke(
        {
            "service_name": "Initial Consultation",
            "requested_date": "tomorrow",
        }
    )

    assert result == {
        "status": "invalid_request",
        "message": "The date must use YYYY-MM-DD format.",
    }
