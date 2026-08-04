"""Interactive terminal client for a stateful agent conversation."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Callable, ContextManager, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
API_BASE_URL_ENV = "APPOINTMENT_API_BASE_URL"


class ChatClientError(RuntimeError):
    """A readable client-side or API communication error."""


@dataclass(frozen=True)
class AgentReply:
    """Fields needed by the terminal presentation layer."""

    response: str
    thread_id: str


class HTTPResponse(Protocol):
    """Small response protocol used to keep client tests independent of HTTP."""

    def read(self) -> bytes: ...


OpenUrl = Callable[..., ContextManager[HTTPResponse]]
SendMessage = Callable[[str, str, str | None], AgentReply]
InputFunction = Callable[[str], str]
OutputFunction = Callable[[str], None]


def agent_message_url(api_base_url: str) -> str:
    """Return the single-turn endpoint URL for a configured API base URL."""

    normalized = api_base_url.strip()
    if not normalized:
        raise ChatClientError("The API base URL must not be blank.")

    try:
        parsed = urlsplit(normalized)
        parsed_port = parsed.port
    except ValueError as exc:
        raise ChatClientError("The API base URL is invalid.") from exc

    if parsed.scheme.lower() not in {"http", "https"}:
        raise ChatClientError("The API base URL must use http:// or https://.")
    if parsed.hostname is None:
        raise ChatClientError("The API base URL must include a host.")
    if parsed.username is not None or parsed.password is not None:
        raise ChatClientError("The API base URL must not include credentials.")
    if parsed.query or parsed.fragment:
        raise ChatClientError(
            "The API base URL must not include a query string or fragment."
        )

    netloc = parsed.hostname
    if ":" in netloc and not netloc.startswith("["):
        netloc = f"[{netloc}]"
    if parsed_port is not None:
        netloc = f"{netloc}:{parsed_port}"

    endpoint_path = f"{parsed.path.rstrip('/')}/agent/message"
    return urlunsplit((parsed.scheme.lower(), netloc, endpoint_path, "", ""))


def _error_detail(error: HTTPError) -> str:
    """Extract a safe FastAPI error detail when the response contains JSON."""

    try:
        payload = json.loads(error.read().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return error.reason or "request failed"

    detail = payload.get("detail") if isinstance(payload, dict) else None
    if isinstance(detail, str) and detail.strip():
        return detail.strip()
    return error.reason or "request failed"


def send_message(
    message: str,
    api_base_url: str,
    thread_id: str | None = None,
    *,
    timeout_seconds: float = 30.0,
    opener: OpenUrl = urlopen,
) -> AgentReply:
    """Send one message and optionally continue an existing API conversation."""

    normalized = message.strip()
    if not normalized:
        raise ChatClientError("Message must not be blank.")

    normalized_thread_id = thread_id.strip() if thread_id is not None else None
    if thread_id is not None and not normalized_thread_id:
        raise ChatClientError("The thread ID must not be blank.")

    request_payload = {"message": normalized}
    if normalized_thread_id is not None:
        request_payload["thread_id"] = normalized_thread_id

    try:
        request = Request(
            agent_message_url(api_base_url),
            data=json.dumps(request_payload).encode("utf-8"),
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
            method="POST",
        )
    except ValueError as exc:
        raise ChatClientError("The API base URL is invalid.") from exc

    try:
        with opener(request, timeout=timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise ChatClientError(
            f"The API returned HTTP {exc.code}: {_error_detail(exc)}"
        ) from exc
    except (URLError, TimeoutError) as exc:
        raise ChatClientError(
            "Cannot reach the API. Start FastAPI and check the configured base URL."
        ) from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ChatClientError("The API returned an invalid JSON response.") from exc

    if not isinstance(payload, dict):
        raise ChatClientError("The API returned an unexpected response shape.")

    response_text = payload.get("response")
    thread_id = payload.get("thread_id")
    if not isinstance(response_text, str) or not response_text.strip():
        raise ChatClientError("The API response did not contain assistant text.")
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ChatClientError("The API response did not contain a thread ID.")

    return AgentReply(response=response_text.strip(), thread_id=thread_id.strip())


def run_chat(
    api_base_url: str,
    *,
    input_function: InputFunction = input,
    output_function: OutputFunction = print,
    send_function: SendMessage = send_message,
) -> None:
    """Run one terminal session while reusing its backend conversation thread."""

    output_function("AI Appointment Assistant")
    output_function('Type "exit" to stop.')
    output_function("Conversation memory is active for this terminal session.")
    output_function("")
    thread_id: str | None = None

    while True:
        try:
            message = input_function("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            output_function("")
            output_function("Chat ended.")
            return

        if message.lower() == "exit":
            output_function("Chat ended.")
            return
        if not message:
            output_function("Please enter a message or type exit.")
            continue

        try:
            reply = send_function(message, api_base_url, thread_id)
        except ChatClientError as exc:
            output_function(f"Error: {exc}")
            continue

        if thread_id is not None and reply.thread_id != thread_id:
            output_function("Error: The API returned a different thread ID.")
            continue

        thread_id = reply.thread_id

        output_function(f"Agent: {reply.response}")
        output_function("")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the optional API base URL without exposing application secrets."""

    parser = argparse.ArgumentParser(
        description="Run the stateful appointment-agent terminal demo."
    )
    parser.add_argument(
        "--api-base-url",
        default=os.getenv(API_BASE_URL_ENV, DEFAULT_API_BASE_URL),
        help=(
            "FastAPI base URL. Defaults to APPOINTMENT_API_BASE_URL or "
            f"{DEFAULT_API_BASE_URL}."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""

    arguments = parse_args(argv)
    try:
        agent_message_url(arguments.api_base_url)
    except ChatClientError as exc:
        print(f"Error: {exc}")
        return 2

    run_chat(arguments.api_base_url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
