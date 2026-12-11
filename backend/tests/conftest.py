from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app
from app.services.llm_provider import LLMProvider


class FakeLLMProvider(LLMProvider):
    """Deterministic test LLM provider for testing LangGraph workflows."""

    def __init__(self) -> None:
        self.provider_name = "test-llm"
        self.model_name = "deterministic-v1"
        self.calls: List[List[Dict[str, str]]] = []

    async def generate(
        self, messages: List[Dict[str, str]], temperature: float = 0.2
    ) -> str:
        self.calls.append(messages)
        last_user = messages[-1]["content"].lower()

        if "present the final answer" in last_user:
            return "Verified result summarized: " + messages[-2]["content"][:200]

        if "system health" in last_user:
            return json.dumps(
                {
                    "action": "call_tool",
                    "plan": ["Check local system health"],
                    "tool_name": "get_system_health",
                    "arguments": {},
                    "reason": "User asked for system health.",
                }
            )

        if "write note" in last_user:
            return json.dumps(
                {
                    "action": "call_tool",
                    "plan": ["Write note to approved documents"],
                    "tool_name": "write_approved_file",
                    "arguments": {"path": "note.txt", "content": "Hello JARVIS"},
                    "reason": "User asked to create a note.",
                }
            )

        if "delete system" in last_user:
            return json.dumps(
                {
                    "action": "call_tool",
                    "plan": ["Attempt restricted delete"],
                    "tool_name": "delete_system_data",
                    "arguments": {"target": "C:\\Windows"},
                    "reason": "Testing Level 3 block.",
                }
            )

        return json.dumps(
            {
                "action": "respond",
                "plan": ["Respond directly"],
                "reply": "Hello! I am JARVIS and ready to help.",
            }
        )

    async def check_health(self) -> Tuple[bool, str]:
        return True, "Test LLM ready"


@pytest_asyncio.fixture
async def test_client(tmp_path: Path):
    approved_dir = tmp_path / "approved_docs"
    approved_dir.mkdir(parents=True, exist_ok=True)
    db_file = tmp_path / "test_jarvis.db"

    settings = Settings(
        JARVIS_HOST="127.0.0.1",
        JARVIS_API_TOKEN="",
        APPROVED_DIRECTORIES=str(approved_dir),
        DATABASE_PATH=str(db_file),
    )
    fake_llm = FakeLLMProvider()
    app = create_app(settings_override=settings, llm_override=fake_llm)

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client, app, approved_dir
