from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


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


def route_specialist(user_message: str) -> SpecialistProfile:
    """Route incoming request to the best-fitting JARVIS specialist persona."""
    lowered = (user_message or "").lower()
    best_name = "general"
    best_hits = 0
    for name, keywords in _KEYWORDS:
        hits = sum(1 for kw in keywords if kw in lowered)
        if hits > best_hits:
            best_hits = hits
            best_name = name
    return SPECIALISTS[best_name]
