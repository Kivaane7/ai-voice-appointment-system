"""Tenant-scoped, read-only customer identity resolution."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.booking import (
    CustomerResolution,
    ExistingCustomerReference,
    normalize_customer_name,
    normalize_customer_phone,
)
from app.db.models.appointment import Customer


class CustomerIdentityService:
    """Resolve existing customers without creating or modifying database rows."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def resolve_existing_customer(
        self,
        *,
        organisation_id: int,
        normalized_phone: str,
        provided_name: str,
    ) -> CustomerResolution:
        """Resolve one exact normalized phone inside one trusted organisation."""

        phone = normalize_customer_phone(normalized_phone)
        name = normalize_customer_name(provided_name)
        customer = self._session.scalar(
            select(Customer).where(
                Customer.organisation_id == organisation_id,
                Customer.phone == phone,
            )
        )

        # The query is tenant-scoped; retain this check as defence in depth for
        # custom session adapters and future repository implementations.
        if customer is None or customer.organisation_id != organisation_id:
            return CustomerResolution(
                status="NOT_FOUND",
                organisation_id=organisation_id,
                provided_name=name,
                normalized_phone=phone,
            )

        return CustomerResolution(
            status="FOUND",
            organisation_id=organisation_id,
            provided_name=name,
            normalized_phone=phone,
            customer=ExistingCustomerReference(
                customer_id=customer.id,
                organisation_id=customer.organisation_id,
                stored_name=customer.name,
                provided_name=name,
                normalized_phone=customer.phone,
                normalized_email=customer.email,
            ),
        )
