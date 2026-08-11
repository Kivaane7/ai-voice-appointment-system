"""Tests for the canonical receptionist system prompt."""

from datetime import date
from pathlib import Path

from app.agent.prompts import build_receptionist_system_prompt

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_receptionist_prompt_contains_role_tools_boundaries_and_examples() -> None:
    prompt = build_receptionist_system_prompt(
        current_date=date(2026, 8, 5),
        business_timezone="Asia/Colombo",
    )

    required_text = (
        "professional AI appointment receptionist",
        "2026-08-05",
        "list_services",
        "find_staff",
        "find_availability",
        "Never invent",
        "exact association between each available time",
        "controlled backend returns confirmed success",
        "verify a cancellation using an appointment reference",
        "verify a future active appointment",
        "reschedule only after operation-specific explicit confirmation",
        "I want to book an appointment",
        "Confirm booking",
        "Write my university assignment",
        "Tool failure",
        "do not introduce yourself",
        "Truth hierarchy",
        "Never contradict a stronger source",
        "which controlled action to handle first",
        "say so truthfully",
    )
    for text in required_text:
        assert text in prompt


def test_graph_imports_prompt_without_competing_inline_system_prompt() -> None:
    graph_source = (PROJECT_ROOT / "app" / "agent" / "graph.py").read_text(
        encoding="utf-8"
    )

    assert "build_receptionist_system_prompt" in graph_source
    assert "SYSTEM_PROMPT =" not in graph_source
