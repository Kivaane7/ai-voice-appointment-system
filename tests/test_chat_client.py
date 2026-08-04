"""Focused tests for the terminal client without live HTTP or Gemini calls."""

from __future__ import annotations

import io
import json
from urllib.error import HTTPError, URLError

import pytest

from scripts.chat_client import (
    AgentReply,
    ChatClientError,
    agent_message_url,
    run_chat,
    send_message,
)


class FakeResponse:
    """Context-managed byte response for the injected URL opener."""

    def __init__(self, payload: object) -> None:
        self.body = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


def test_send_message_posts_normalized_text_and_reads_reply() -> None:
    captured: dict[str, object] = {}

    def fake_opener(request, *, timeout):
        captured["url"] = request.full_url
        captured["method"] = request.method
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        captured["content_type"] = request.headers["Content-type"]
        captured["timeout"] = timeout
        return FakeResponse(
            {
                "response": "Hello, I can help with appointment requests.",
                "thread_id": "demo-thread",
            }
        )

    reply = send_message(
        "  Hello  ",
        "http://127.0.0.1:8000/",
        timeout_seconds=5,
        opener=fake_opener,
    )

    assert reply == AgentReply(
        response="Hello, I can help with appointment requests.",
        thread_id="demo-thread",
    )
    assert captured == {
        "url": "http://127.0.0.1:8000/agent/message",
        "method": "POST",
        "payload": {"message": "Hello"},
        "content_type": "application/json",
        "timeout": 5,
    }


def test_send_message_includes_existing_thread_id() -> None:
    captured: dict[str, object] = {}

    def fake_opener(request, *, timeout):
        del timeout
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse(
            {
                "response": "Your name is Kivi.",
                "thread_id": "existing-thread",
            }
        )

    reply = send_message(
        "What is my name?",
        "http://127.0.0.1:8000",
        "existing-thread",
        opener=fake_opener,
    )

    assert captured["payload"] == {
        "message": "What is my name?",
        "thread_id": "existing-thread",
    }
    assert reply.thread_id == "existing-thread"


def test_send_message_reports_fastapi_error_detail() -> None:
    error = HTTPError(
        url="http://127.0.0.1:8000/agent/message",
        code=503,
        msg="Service Unavailable",
        hdrs=None,
        fp=io.BytesIO(b'{"detail":"AI provider is not configured."}'),
    )

    def fake_opener(_request, *, timeout):
        del timeout
        raise error

    with pytest.raises(ChatClientError, match="HTTP 503.*not configured"):
        send_message("Hello", "http://127.0.0.1:8000", opener=fake_opener)


def test_send_message_reports_unavailable_backend() -> None:
    def fake_opener(_request, *, timeout):
        del timeout
        raise URLError("connection refused")

    with pytest.raises(ChatClientError, match="Cannot reach the API"):
        send_message("Hello", "http://127.0.0.1:8000", opener=fake_opener)


def test_run_chat_displays_responses_and_exits_cleanly() -> None:
    entered = iter(
        [
            "My name is Asha and I need a consultation.",
            "What is my name?",
            "What did I say I needed?",
            "exit",
        ]
    )
    sent: list[tuple[str, str, str | None]] = []
    output: list[str] = []

    def fake_send(
        message: str,
        api_base_url: str,
        thread_id: str | None,
    ) -> AgentReply:
        sent.append((message, api_base_url, thread_id))
        return AgentReply(response=f"Reply to {message}", thread_id="thread-1")

    run_chat(
        "http://test-api",
        input_function=lambda _prompt: next(entered),
        output_function=output.append,
        send_function=fake_send,
    )

    assert sent == [
        (
            "My name is Asha and I need a consultation.",
            "http://test-api",
            None,
        ),
        ("What is my name?", "http://test-api", "thread-1"),
        ("What did I say I needed?", "http://test-api", "thread-1"),
    ]
    assert "Conversation memory is active for this terminal session." in output
    assert "Agent: Reply to What is my name?" in output
    assert output[-1] == "Chat ended."


def test_run_chat_keeps_running_after_readable_client_error() -> None:
    entered = iter(["Hello", "exit"])
    output: list[str] = []

    def failing_send(
        _message: str,
        _api_base_url: str,
        _thread_id: str | None,
    ) -> AgentReply:
        raise ChatClientError("Cannot reach the API.")

    run_chat(
        "http://test-api",
        input_function=lambda _prompt: next(entered),
        output_function=output.append,
        send_function=failing_send,
    )

    assert "Error: Cannot reach the API." in output
    assert output[-1] == "Chat ended."


def test_run_chat_retains_thread_after_recoverable_error() -> None:
    entered = iter(["First", "Temporary failure", "Continue", "exit"])
    supplied_threads: list[str | None] = []
    call_number = 0

    def sometimes_failing_send(
        _message: str,
        _api_base_url: str,
        thread_id: str | None,
    ) -> AgentReply:
        nonlocal call_number
        call_number += 1
        supplied_threads.append(thread_id)
        if call_number == 2:
            raise ChatClientError("Temporary error.")
        return AgentReply(response="Reply", thread_id="thread-1")

    run_chat(
        "http://test-api",
        input_function=lambda _prompt: next(entered),
        output_function=lambda _message: None,
        send_function=sometimes_failing_send,
    )

    assert supplied_threads == [None, "thread-1", "thread-1"]


def test_run_chat_rejects_changed_thread_id() -> None:
    entered = iter(["First", "Second", "exit"])
    output: list[str] = []
    call_number = 0

    def mismatched_send(
        _message: str,
        _api_base_url: str,
        _thread_id: str | None,
    ) -> AgentReply:
        nonlocal call_number
        call_number += 1
        returned_thread = "thread-1" if call_number == 1 else "thread-2"
        return AgentReply(response="Reply", thread_id=returned_thread)

    run_chat(
        "http://test-api",
        input_function=lambda _prompt: next(entered),
        output_function=output.append,
        send_function=mismatched_send,
    )

    assert "Error: The API returned a different thread ID." in output


def test_send_message_rejects_blank_thread_id() -> None:
    with pytest.raises(ChatClientError, match="thread ID must not be blank"):
        send_message("Hello", "http://127.0.0.1:8000", "   ")


def test_agent_message_url_rejects_blank_base_url() -> None:
    with pytest.raises(ChatClientError, match="must not be blank"):
        agent_message_url("   ")


@pytest.mark.parametrize(
    ("api_base_url", "expected_message"),
    [
        ("not-a-url", "must use http:// or https://"),
        ("ftp://example.com", "must use http:// or https://"),
        ("http://", "must include a host"),
        ("http://example.com:invalid", "is invalid"),
        ("http://user:secret@example.com", "must not include credentials"),
        ("http://example.com?debug=true", "query string or fragment"),
    ],
)
def test_agent_message_url_rejects_unsafe_or_malformed_urls(
    api_base_url: str,
    expected_message: str,
) -> None:
    with pytest.raises(ChatClientError, match=expected_message):
        agent_message_url(api_base_url)


def test_agent_message_url_preserves_safe_path_prefix() -> None:
    assert (
        agent_message_url("https://example.com/api/")
        == "https://example.com/api/agent/message"
    )
