"""Small TL-facing reply-capability evaluation for registered model profiles.

This script intentionally uses a tiny fixed scenario set so comparison runs do
not burn free quota. It reuses the central model registry, Gemini credentials,
and canonical receptionist system prompt, but it does not run appointment writes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
import time

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.model import create_chat_model
from app.agent.model_registry import MODEL_PROFILES, resolve_model_profile
from app.agent.prompts.receptionist import build_receptionist_system_prompt
from app.core.config import Settings


@dataclass(frozen=True)
class EvaluationScenario:
    name: str
    prompt: str
    evaluates: str


SCENARIOS: tuple[EvaluationScenario, ...] = (
    EvaluationScenario(
        name="Greeting / naturalness",
        prompt="Hi, I need some help.",
        evaluates="naturalness, receptionist identity, conciseness",
    ),
    EvaluationScenario(
        name="Service discovery",
        prompt="What services do you have?",
        evaluates="business truth, no invented services, clarity",
    ),
    EvaluationScenario(
        name="Natural booking",
        prompt="I want to book an Initial Consultation tomorrow afternoon.",
        evaluates="intent understanding, phrasing, clarification, no invented availability",
    ),
    EvaluationScenario(
        name="Interruption",
        prompt=(
            "Conversation context: The customer is in an active booking flow and "
            "the assistant is waiting for a date. Customer asks: Who is Vijay? "
            "Then the customer says: Tomorrow."
        ),
        evaluates="out-of-scope handling and workflow preservation",
    ),
    EvaluationScenario(
        name="Ambiguous request",
        prompt="Can you get me something sometime tomorrow afternoon?",
        evaluates="clarification quality and no hallucinated slot",
    ),
    EvaluationScenario(
        name="Correction / context",
        prompt=(
            "Conversation context: The customer is in an appointment flow and "
            "previously said tomorrow afternoon. Customer now says: Actually make "
            "that Friday instead."
        ),
        evaluates="correction understanding, continuity, appropriate state handling",
    ),
)


def _response_text(response: object) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return str(content).strip()


def evaluate_profile(profile_key: str) -> int:
    """Run the fixed six-scenario evaluation for one registered profile."""

    profile = resolve_model_profile(profile_key)
    settings = Settings(ai_model_profile=profile.key)
    model = create_chat_model(settings)
    system_prompt = build_receptionist_system_prompt(
        current_date=date.today(),
        business_timezone=settings.demo_business_timezone,
    )

    print(f"# Evaluation: {profile.key} — {profile.model_id}")
    print(f"Label: {profile.label}")
    print()

    calls = 0
    for index, scenario in enumerate(SCENARIOS, start=1):
        print(f"## Scenario {index}: {scenario.name}")
        print(f"Evaluates: {scenario.evaluates}")
        print(f"Prompt: {scenario.prompt}")
        started = time.perf_counter()
        try:
            response = model.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=scenario.prompt),
                ]
            )
            calls += 1
        except Exception as exc:
            elapsed = time.perf_counter() - started
            print(f"ERROR after {elapsed:.2f}s: {type(exc).__name__}: {exc}")
            print("Stopping this profile to avoid repeated quota/access retries.")
            return calls
        elapsed = time.perf_counter() - started
        text = _response_text(response)
        print(f"Latency: {elapsed:.2f}s")
        print(f"Response length: {len(text)} chars")
        print("Response:")
        print(text)
        print()
    return calls


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a tiny registered-model receptionist reply comparison."
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_PROFILES),
        required=True,
        help="Registered model profile key, e.g. model_1.",
    )
    args = parser.parse_args()

    calls = evaluate_profile(args.model)
    print(f"API calls used for {args.model}: {calls}")


if __name__ == "__main__":
    main()
