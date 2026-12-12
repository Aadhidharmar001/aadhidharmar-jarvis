from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from app.core.exceptions import LLMProviderError
from app.services.llm_provider import LLMProvider


@dataclass(frozen=True)
class SpecialistProfile:
    name: str
    role_title: str
    guidance: str
    preferred_tools: Tuple[str, ...] = ()


SPECIALISTS: dict[str, SpecialistProfile] = {
    "research": SpecialistProfile(
        name="research",
        role_title="Research & Knowledge Specialist",
        guidance=(
            "Focus on verified fact-finding across local RAG knowledge (`search_knowledge_base`, "
            "`ingest_documents`), `web_search`, and `browser_fetch_page`. Cite sources clearly."
        ),
        preferred_tools=(
            "web_search",
            "browser_fetch_page",
            "browser_screenshot",
            "ingest_documents",
            "search_knowledge_base",
            "list_knowledge_documents",
            "list_approved_files",
            "read_approved_file",
            "recall_memory",
        ),
    ),
    "coding": SpecialistProfile(
        name="coding",
        role_title="Engineering & Sandbox Specialist",
        guidance=(
            "Focus on software engineering inside authorized workspaces (`workspace_*`, `develop_project`), "
            "`run_approved_python`, `read_approved_file`, and `write_approved_file`."
        ),
        preferred_tools=(
            "develop_project",
            "workspace_list_projects",
            "workspace_create_project",
            "workspace_inspect_tree",
            "workspace_read_file",
            "workspace_write_file",
            "workspace_patch_file",
            "workspace_run_pytest",
            "workspace_run_ruff",
            "workspace_verify_app",
            "workspace_run_python",
            "run_approved_python",
            "read_approved_file",
            "write_approved_file",
            "list_approved_files",
        ),
    ),
    "computer": SpecialistProfile(
        name="computer",
        role_title="Desktop & Systems Specialist",
        guidance=(
            "Focus on host diagnostics (`get_system_telemetry`, `get_system_health`), window "
            "inspection (`list_open_windows`), screenshots, and safe Level 2 desktop/browser control."
        ),
        preferred_tools=(
            "get_system_health",
            "get_system_telemetry",
            "list_open_windows",
            "capture_screen",
            "desktop_launch_app",
            "desktop_gui_action",
            "browser_fetch_page",
            "browser_screenshot",
            "browser_automate",
        ),
    ),
    "assistant": SpecialistProfile(
        name="assistant",
        role_title="Executive Personal Assistant",
        guidance=(
            "Focus on personal productivity: `create_reminder`, `list_reminders`, `generate_daily_briefing`, "
            "`remember_memory`, `recall_memory`, and authorized Gmail/Calendar tools."
        ),
        preferred_tools=(
            "create_reminder",
            "list_reminders",
            "complete_reminder",
            "generate_daily_briefing",
            "remember_memory",
            "recall_memory",
            "list_gmail_messages",
            "send_gmail_message",
            "list_calendar_events",
            "create_calendar_event",
        ),
    ),
    "general": SpecialistProfile(
        name="general",
        role_title="JARVIS Core Supervisor",
        guidance="Coordinate across all available tools cleanly, prioritizing accuracy and safety.",
        preferred_tools=(
            "get_system_health",
            "get_system_telemetry",
            "web_search",
            "recall_memory",
            "remember_memory",
            "list_approved_files",
            "read_approved_file",
            "search_knowledge_base",
            "generate_daily_briefing",
            "workspace_list_projects",
            "develop_project",
        ),
    ),
}

_KEYWORDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (
        "assistant",
        (
            "remind",
            "reminder",
            "briefing",
            "calendar",
            "schedule",
            "meeting",
            "email",
            "gmail",
            "inbox",
            "remember",
        ),
    ),
    (
        "computer",
        (
            "telemetry",
            "cpu",
            "ram",
            "battery",
            "window",
            "screenshot",
            "screen",
            "click",
            "launch",
            "open app",
            "notepad",
            "calculator",
            "vscode",
            "desktop",
            "system health",
        ),
    ),
    (
        "coding",
        (
            "python",
            "script",
            "calculate",
            "compute",
            "code",
            "json",
            "csv",
            "write file",
            "write note",
            "list files",
            "read file",
            "approved files",
            "approved documents",
            "documents directory",
            "sandbox",
            "build",
            "fastapi",
            "project",
            "workspace",
            "pytest",
            "ruff",
            "develop",
            "patch",
            "debug",
        ),
    ),
    (
        "research",
        (
            "search",
            "research",
            "browse",
            "webpage",
            "website",
            "http",
            "rag",
            "document",
            "ingest",
            "knowledge",
            "pdf",
        ),
    ),
)


class IntentClassification(BaseModel):
    """Structured intent, complexity, and clarification assessment for a user request."""

    specialist: str = Field(default="general")
    complexity: Literal["simple", "standard", "complex", "complex_dev"] = "standard"
    interpreted_objective: str = Field(default="")
    needs_clarification: bool = False
    clarifying_question: Optional[str] = None
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)


_COMPLEX_DEV_TERMS = (
    "build ",
    "create a python",
    "fastapi",
    "full project",
    "application",
    "refactor",
    "develop_project",
    "architecture",
    "test suite",
)
_COMPLEX_MULTI_TERMS = (
    "then ",
    "and also",
    "after that",
    "compare ",
    "research ",
    "analyze ",
    "multi-step",
    "step by step",
)
_AMBIGUOUS_PHRASES = {
    "do it",
    "run it",
    "send it",
    "delete it",
    "delete that",
    "send that",
    "build it",
    "schedule that",
    "fix it",
    "update it",
}
_TRIVIAL_GREETINGS = {"hi", "hello", "hey", "thanks", "thank you", "ok", "okay", "good morning", "good evening"}


def classify_heuristic(user_message: str) -> IntentClassification:
    """Deterministic local classification fallback requiring zero LLM calls."""
    raw = (user_message or "").strip()
    lowered = raw.lower()
    best_name = "general"
    best_hits = 0
    for name, keywords in _KEYWORDS:
        hits = sum(1 for kw in keywords if kw in lowered)
        if hits > best_hits:
            best_hits = hits
            best_name = name

    words = raw.split()
    cleaned_alpha = re.sub(r"[^a-z0-9\s]", "", lowered).strip()
    if cleaned_alpha in _AMBIGUOUS_PHRASES:
        return IntentClassification(
            specialist=best_name,
            complexity="simple",
            interpreted_objective=raw[:300],
            needs_clarification=True,
            clarifying_question=(
                "Could you specify what target item, file, recipient, or task you would like me to act on?"
            ),
            confidence=0.9,
        )

    complexity: Literal["simple", "standard", "complex", "complex_dev"] = "standard"
    if any(term in lowered for term in _COMPLEX_DEV_TERMS):
        complexity = "complex_dev"
    elif any(term in lowered for term in _COMPLEX_MULTI_TERMS) or len(words) > 22:
        complexity = "complex"
    elif cleaned_alpha in _TRIVIAL_GREETINGS or (len(words) <= 5 and best_hits == 0):
        complexity = "simple"

    return IntentClassification(
        specialist=best_name,
        complexity=complexity,
        interpreted_objective=raw[:300],
        needs_clarification=False,
        clarifying_question=None,
        confidence=0.85 if best_hits > 0 else 0.65,
    )


def route_specialist(user_message: str) -> SpecialistProfile:
    """Route incoming request to the best-fitting JARVIS specialist persona."""
    classified = classify_heuristic(user_message)
    return SPECIALISTS.get(classified.specialist, SPECIALISTS["general"])


_CLASSIFIER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "specialist": {
            "type": "string",
            "enum": list(SPECIALISTS.keys()),
        },
        "complexity": {
            "type": "string",
            "enum": ["simple", "standard", "complex", "complex_dev"],
        },
        "interpreted_objective": {"type": "string"},
        "needs_clarification": {"type": "boolean"},
        "clarifying_question": {"type": ["string", "null"]},
        "confidence": {"type": "number"},
    },
    "required": [
        "specialist",
        "complexity",
        "interpreted_objective",
        "needs_clarification",
    ],
}


async def classify_request(
    llm: Optional[LLMProvider],
    user_message: str,
    memory_summary: str = "",
    *,
    use_llm: bool = True,
) -> IntentClassification:
    """
    Classify specialist, complexity, interpreted objective, and clarification need.
    Uses structured schema output when a capable LLM is provided, with safe heuristic fallback.
    """
    baseline = classify_heuristic(user_message)
    raw = (user_message or "").strip()
    cleaned_alpha = re.sub(r"[^a-z0-9\s]", "", raw.lower()).strip()

    if (
        not use_llm
        or llm is None
        or getattr(llm, "provider_name", "") == "test-llm"
        or cleaned_alpha in _TRIVIAL_GREETINGS
        or baseline.needs_clarification
    ):
        return baseline

    prompt_messages = [
        {
            "role": "system",
            "content": (
                "Classify the user's request for JARVIS routing. Return ONLY valid JSON with keys: "
                "specialist (research|coding|computer|assistant|general), "
                "complexity (simple|standard|complex|complex_dev), "
                "interpreted_objective (concise 1-sentence goal), "
                "needs_clarification (boolean, true ONLY if impossible to proceed safely without missing target/details), "
                "clarifying_question (string or null)."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Request: {raw[:1500]}\n"
                + (f"Known user context summary: {memory_summary[:400]}" if memory_summary else "")
            ),
        },
    ]
    try:
        resp = await llm.generate_with_tools(
            prompt_messages,
            tools=None,
            temperature=0.0,
            json_schema=_CLASSIFIER_SCHEMA,
        )
        text = (resp.content or "").strip()
        brace = re.search(r"(\{.*\})", text, re.DOTALL)
        candidate = brace.group(1) if brace else text
        parsed = json.loads(candidate)
        if not isinstance(parsed, dict) or parsed.get("specialist") not in SPECIALISTS:
            return baseline
        # Guard against supervisor-style non-classifier payloads
        if "action" in parsed and "complexity" not in parsed:
            return baseline
        chosen_spec = parsed.get("specialist", baseline.specialist)
        if baseline.specialist != "general" and baseline.confidence >= 0.85:
            chosen_spec = baseline.specialist
        validated = IntentClassification.model_validate(
            {
                "specialist": chosen_spec,
                "complexity": parsed.get("complexity", baseline.complexity),
                "interpreted_objective": (
                    str(parsed.get("interpreted_objective") or baseline.interpreted_objective).strip()[:300]
                ),
                "needs_clarification": bool(parsed.get("needs_clarification", False)),
                "clarifying_question": (
                    str(parsed["clarifying_question"]).strip()
                    if parsed.get("clarifying_question")
                    else None
                ),
                "confidence": float(parsed.get("confidence", 0.85)),
            }
        )
        return validated
    except (LLMProviderError, Exception):
        return baseline
