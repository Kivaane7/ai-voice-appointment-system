from app.db.models import AppointmentOperation
from app.db.models.appointment import Appointment


def test_appointment_has_booking_idempotency_column() -> None:
    column = Appointment.__table__.c.booking_idempotency_key

    assert column.type.length == 64
    assert column.nullable is True
    assert {
        constraint.name
        for constraint in Appointment.__table__.constraints
    } >= {"uq_appointments_booking_idempotency_key"}


def test_appointment_operation_schema_matches_migration_contract() -> None:
    table = AppointmentOperation.__table__

    assert table.name == "appointment_operations"
    assert set(table.c.keys()) == {
        "id",
        "organisation_id",
        "appointment_id",
        "operation_type",
        "idempotency_key",
        "status",
        "result_appointment_id",
        "created_at",
        "completed_at",
    }
    assert table.c.id.type.python_type is int
    assert table.c.organisation_id.nullable is False
    assert table.c.appointment_id.nullable is False
    assert table.c.operation_type.type.length == 32
    assert table.c.idempotency_key.type.length == 128
    assert table.c.idempotency_key.nullable is False
    assert table.c.status.type.length == 32
    assert table.c.status.nullable is False
    assert table.c.result_appointment_id.nullable is True
    assert table.c.created_at.nullable is False
    assert table.c.completed_at.nullable is True

    constraint_names = {constraint.name for constraint in table.constraints}
    assert (
        "ck_appointment_operations_valid_appointment_operation_type"
        in constraint_names
    )
    assert (
        "ck_appointment_operations_valid_appointment_operation_status"
        in constraint_names
    )
    assert "uq_appointment_operations_idempotency_key" in constraint_names
