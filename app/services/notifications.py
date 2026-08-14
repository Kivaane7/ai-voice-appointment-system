"""Provider-neutral notification delivery adapters for appointment automation."""

from __future__ import annotations

from dataclasses import dataclass
from email.message import EmailMessage
import logging
import smtplib
from typing import Protocol

from app.core.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NotificationDeliveryResult:
    """Provider metadata safe to persist after a successful send."""

    provider: str
    provider_message_id: str | None = None


@dataclass(frozen=True)
class NotificationPayload:
    """Provider-neutral outbound notification payload."""

    notification_id: int
    organisation_id: int
    appointment_id: int
    appointment_reference: str
    channel: str
    notification_type: str
    subject: str
    body: str
    recipient_phone: str | None = None
    recipient_email: str | None = None


class NotificationDeliveryAdapter(Protocol):
    """Delivery boundary implemented by safe demo and real providers."""

    def deliver(self, payload: NotificationPayload) -> NotificationDeliveryResult:
        """Deliver a notification or raise a controlled provider exception."""


class LogNotificationDeliveryAdapter:
    """Safe demo adapter that records success without external network delivery."""

    provider_name = "log"

    def deliver(self, payload: NotificationPayload) -> NotificationDeliveryResult:
        logger.info(
            "demo_notification_delivery notification_id=%s organisation_id=%s appointment_id=%s reference=%s channel=%s type=%s",
            payload.notification_id,
            payload.organisation_id,
            payload.appointment_id,
            payload.appointment_reference,
            payload.channel,
            payload.notification_type,
        )
        return NotificationDeliveryResult(
            provider=self.provider_name,
            provider_message_id=f"log-{payload.notification_id}",
        )


class TwilioSmsNotificationAdapter:
    """SMS notification adapter; tests inject a fake Twilio-compatible client."""

    provider_name = "twilio"

    def __init__(self, *, settings: Settings, client=None) -> None:
        self._settings = settings
        self._client = client

    def deliver(self, payload: NotificationPayload) -> NotificationDeliveryResult:
        if payload.channel != "SMS":
            raise ValueError("Twilio SMS adapter only supports SMS payloads.")
        if not payload.recipient_phone:
            raise ValueError("SMS recipient phone is required.")
        if not self._settings.twilio_phone_number:
            raise RuntimeError("TWILIO_PHONE_NUMBER is required for SMS delivery.")
        client = self._client or self._build_client()
        message = client.messages.create(
            body=payload.body,
            from_=self._settings.twilio_phone_number,
            to=payload.recipient_phone,
        )
        return NotificationDeliveryResult(
            provider=self.provider_name,
            provider_message_id=getattr(message, "sid", None),
        )

    def _build_client(self):
        if not self._settings.twilio_account_sid or self._settings.twilio_auth_token is None:
            raise RuntimeError("Twilio SMS credentials are not configured.")
        from twilio.rest import Client

        return Client(
            self._settings.twilio_account_sid,
            self._settings.twilio_auth_token.get_secret_value(),
        )


class SmtpEmailNotificationAdapter:
    """SMTP email adapter with injectable transport for tests."""

    provider_name = "smtp"

    def __init__(self, *, settings: Settings, smtp_factory=None) -> None:
        self._settings = settings
        self._smtp_factory = smtp_factory

    def deliver(self, payload: NotificationPayload) -> NotificationDeliveryResult:
        if payload.channel != "EMAIL":
            raise ValueError("SMTP adapter only supports EMAIL payloads.")
        if not payload.recipient_email:
            raise ValueError("Email recipient is required.")
        if not self._settings.smtp_host or not self._settings.notification_from_email:
            raise RuntimeError("SMTP host/from address are not configured.")

        message = EmailMessage()
        message["Subject"] = payload.subject
        message["From"] = self._settings.notification_from_email
        message["To"] = payload.recipient_email
        message.set_content(payload.body)

        smtp_factory = self._smtp_factory or smtplib.SMTP
        with smtp_factory(self._settings.smtp_host, self._settings.smtp_port) as smtp:
            if self._settings.smtp_use_tls:
                smtp.starttls()
            if self._settings.smtp_username and self._settings.smtp_password is not None:
                smtp.login(
                    self._settings.smtp_username,
                    self._settings.smtp_password.get_secret_value(),
                )
            response = smtp.send_message(message)
        provider_message_id = None if response else f"smtp-{payload.notification_id}"
        return NotificationDeliveryResult(
            provider=self.provider_name,
            provider_message_id=provider_message_id,
        )
