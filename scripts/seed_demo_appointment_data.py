"""Idempotently seed fictional data for the read-only receptionist demo."""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from sqlalchemy import select

from app.core.config import Settings, get_settings
from app.db.models.appointment import (
    Appointment,
    AppointmentHold,
    AvailabilityRule,
    BlockedPeriod,
    Customer,
    Location,
    Service,
    Staff,
    StaffService,
)
from app.db.models.tenancy import Organisation
from app.db.models.knowledge import KnowledgeDocument
from app.db.session import get_session_factory
from app.services.knowledge import DEMO_KNOWLEDGE_DOCUMENTS, KnowledgeRepository


def _next_weekday(start: date) -> date:
    candidate = start + timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate += timedelta(days=1)
    return candidate


def seed_demo_data(
    *,
    settings: Settings | None = None,
    session_factory=None,
    today: date | None = None,
) -> dict[str, int]:
    """Create missing demo records without deleting or duplicating data."""

    active_settings = settings or get_settings()
    active_session_factory = session_factory or get_session_factory()
    timezone = ZoneInfo(active_settings.demo_business_timezone)
    target_date = _next_weekday(today or datetime.now(timezone).date())
    created = {
        "organisations": 0,
        "locations": 0,
        "services": 0,
        "staff": 0,
        "assignments": 0,
        "availability_rules": 0,
        "blocked_periods": 0,
        "customers": 0,
        "appointments": 0,
        "holds": 0,
        "knowledge_documents": 0,
    }

    with active_session_factory() as session:
        organisation = session.scalar(
            select(Organisation).where(
                Organisation.slug == active_settings.demo_organisation_slug
            )
        )
        if organisation is None:
            organisation = Organisation(
                name="Techorin Demonstration Services",
                slug=active_settings.demo_organisation_slug,
                timezone=active_settings.demo_business_timezone,
            )
            session.add(organisation)
            session.flush()
            created["organisations"] += 1

        location = session.scalar(
            select(Location).where(
                Location.organisation_id == organisation.id,
                Location.name == "Main Demo Office",
            )
        )
        if location is None:
            location = Location(
                organisation_id=organisation.id,
                name="Main Demo Office",
                address="Fictional demonstration location",
                timezone=active_settings.demo_business_timezone,
                is_active=True,
            )
            session.add(location)
            session.flush()
            created["locations"] += 1

        service_specs = {
            "Initial Consultation": (
                "A first discussion to understand the customer's requirements.",
                60,
            ),
            "Follow-up Session": (
                "A follow-up discussion for an existing service request.",
                30,
            ),
            "Document Review": (
                "A structured review of customer-provided documents.",
                45,
            ),
        }
        services: dict[str, Service] = {}
        for name, (description, duration) in service_specs.items():
            service = session.scalar(
                select(Service).where(
                    Service.organisation_id == organisation.id,
                    Service.name == name,
                )
            )
            if service is None:
                service = Service(
                    organisation_id=organisation.id,
                    name=name,
                    description=description,
                    duration_minutes=duration,
                    price=None,
                    is_active=True,
                )
                session.add(service)
                session.flush()
                created["services"] += 1
            services[name] = service

        staff_specs = {
            "Asha Perera": ("Initial Consultation", "Follow-up Session"),
            "Nimal Fernando": ("Initial Consultation", "Document Review"),
            "Maya Silva": ("Follow-up Session", "Document Review"),
        }
        staff_members: dict[str, Staff] = {}
        for name, service_names in staff_specs.items():
            staff = session.scalar(
                select(Staff).where(
                    Staff.organisation_id == organisation.id,
                    Staff.name == name,
                )
            )
            if staff is None:
                staff = Staff(
                    organisation_id=organisation.id,
                    name=name,
                    is_active=True,
                )
                session.add(staff)
                session.flush()
                created["staff"] += 1
            staff_members[name] = staff
            for service_name in service_names:
                service = services[service_name]
                assignment = session.scalar(
                    select(StaffService).where(
                        StaffService.staff_id == staff.id,
                        StaffService.service_id == service.id,
                    )
                )
                if assignment is None:
                    session.add(
                        StaffService(
                            staff_id=staff.id,
                            service_id=service.id,
                        )
                    )
                    created["assignments"] += 1

            for weekday in range(5):
                rule = session.scalar(
                    select(AvailabilityRule).where(
                        AvailabilityRule.organisation_id == organisation.id,
                        AvailabilityRule.staff_id == staff.id,
                        AvailabilityRule.location_id == location.id,
                        AvailabilityRule.day_of_week == weekday,
                        AvailabilityRule.start_time == time(9, 0),
                        AvailabilityRule.end_time == time(17, 0),
                    )
                )
                if rule is None:
                    session.add(
                        AvailabilityRule(
                            organisation_id=organisation.id,
                            staff_id=staff.id,
                            location_id=location.id,
                            day_of_week=weekday,
                            start_time=time(9, 0),
                            end_time=time(17, 0),
                        )
                    )
                    created["availability_rules"] += 1

        blocked_start = datetime.combine(
            target_date,
            time(12, 0),
            tzinfo=timezone,
        )
        blocked_end = blocked_start + timedelta(hours=1)
        blocked = session.scalar(
            select(BlockedPeriod).where(
                BlockedPeriod.organisation_id == organisation.id,
                BlockedPeriod.staff_id == staff_members["Asha Perera"].id,
                BlockedPeriod.reason == "Fictional demo blocked period",
            )
        )
        if blocked is None:
            session.add(
                BlockedPeriod(
                    organisation_id=organisation.id,
                    staff_id=staff_members["Asha Perera"].id,
                    start_datetime=blocked_start,
                    end_datetime=blocked_end,
                    reason="Fictional demo blocked period",
                )
            )
            created["blocked_periods"] += 1
        else:
            blocked.start_datetime = blocked_start
            blocked.end_datetime = blocked_end

        customer = session.scalar(
            select(Customer).where(
                Customer.organisation_id == organisation.id,
                Customer.phone == "+94000000000",
            )
        )
        if customer is None:
            customer = Customer(
                organisation_id=organisation.id,
                name="Demo Customer",
                phone="+94000000000",
                email="demo.customer@example.invalid",
            )
            session.add(customer)
            session.flush()
            created["customers"] += 1

        appointment = session.scalar(
            select(Appointment).where(
                Appointment.reference == "DEMO-OCCUPIED-001"
            )
        )
        if appointment is None:
            appointment_start = datetime.combine(
                target_date,
                time(15, 0),
                tzinfo=timezone,
            )
            session.add(
                Appointment(
                    organisation_id=organisation.id,
                    customer_id=customer.id,
                    service_id=services["Initial Consultation"].id,
                    staff_id=staff_members["Nimal Fernando"].id,
                    location_id=location.id,
                    reference="DEMO-OCCUPIED-001",
                    start_time=appointment_start,
                    end_time=appointment_start + timedelta(hours=1),
                    status="CONFIRMED",
                    notes="Fictional occupied slot for demo verification.",
                )
            )
            created["appointments"] += 1
        else:
            appointment_start = datetime.combine(
                target_date,
                time(15, 0),
                tzinfo=timezone,
            )
            appointment.start_time = appointment_start
            appointment.end_time = appointment_start + timedelta(hours=1)
            appointment.status = "CONFIRMED"

        hold = session.scalar(
            select(AppointmentHold).where(
                AppointmentHold.organisation_id == organisation.id,
                AppointmentHold.session_id == "demo-hold-001",
            )
        )
        if hold is None:
            hold_start = datetime.combine(
                target_date,
                time(10, 0),
                tzinfo=timezone,
            )
            session.add(
                AppointmentHold(
                    organisation_id=organisation.id,
                    staff_id=staff_members["Maya Silva"].id,
                    start_time=hold_start,
                    end_time=hold_start + timedelta(hours=1),
                    session_id="demo-hold-001",
                    expires_at=datetime.now(timezone) + timedelta(days=2),
                )
            )
            created["holds"] += 1
        else:
            hold_start = datetime.combine(
                target_date,
                time(10, 0),
                tzinfo=timezone,
            )
            hold.start_time = hold_start
            hold.end_time = hold_start + timedelta(hours=1)
            hold.expires_at = datetime.now(timezone) + timedelta(days=2)

        knowledge_repository = KnowledgeRepository()
        before_count = session.scalar(
            select(KnowledgeDocument)
            .where(KnowledgeDocument.organisation_id == organisation.id)
            .limit(1)
        )
        for document in DEMO_KNOWLEDGE_DOCUMENTS:
            knowledge_repository.upsert_document(
                session,
                organisation_id=organisation.id,
                document=document,
            )
        after_stats = knowledge_repository.stats(session, organisation.id)
        created["knowledge_documents"] = (
            int(after_stats["document_count"]) if before_count is None else 0
        )

        session.commit()

    return created


def main() -> None:
    created = seed_demo_data()
    summary = ", ".join(f"{name}={count}" for name, count in created.items())
    print(f"Demo seed completed safely: {summary}")


if __name__ == "__main__":
    main()
