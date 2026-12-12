from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.core.exceptions import SecurityViolationError, ToolExecutionError
from app.main import create_app
from app.services.llm_provider import LLMProvider
from app.tools.browser_tools import validate_public_http_url
from app.tools.desktop_tools import DesktopGuiActionInput, validate_gui_action
from app.tools.sandbox_tools import execute_sandboxed_python, validate_python_ast


class MultiStepFakeLLM(LLMProvider):
    """Simulates a multi-step reasoning LLM that chains 2 tools or loops infinitely."""

    def __init__(self, *, infinite_loop: bool = False) -> None:
        self.provider_name = "test-llm"
        self.model_name = "multistep-v1"
        self.infinite_loop = infinite_loop
        self.step = 0

    async def generate(
        self, messages: List[Dict[str, str]], temperature: float = 0.2
    ) -> str:
        self.step += 1
        last_user = messages[-1]["content"].lower()

        if self.infinite_loop:
            if "present the final answer" in last_user and self.step > 4:
                return "Synthesized after max tool call limit."
            return json.dumps(
                {
                    "action": "call_tool",
                    "plan": ["Keep checking health"],
                    "tool_name": "get_system_health",
                    "arguments": {},
                }
            )

        if last_user == "present the final answer based on this verified result." and not self.infinite_loop:
            return "Verified result summarized: " + messages[-2]["content"]

        if (
            len(messages) >= 2
            and "run_approved_python" in messages[-2]["content"]
            and "present the final answer" in last_user
        ):
            return json.dumps(
                {
                    "action": "respond",
                    "plan": ["Run calculation in Python sandbox", "Summarize output"],
                    "reply": "Verified result summarized: " + messages[-2]["content"],
                }
            )

        if "run python" in last_user and "review the verified tool output" not in last_user:
            return json.dumps(
                {
                    "action": "call_tool",
                    "plan": ["Run calculation in Python sandbox"],
                    "tool_name": "run_approved_python",
                    "arguments": {
                        "code": "import math\nprint(round(math.sqrt(144) + 30))",
                        "purpose": "Calculate 12 + 30",
                    },
                }
            )

        if self.step == 1:
            return json.dumps(
                {
                    "action": "call_tool",
                    "plan": ["Check system health", "Check live telemetry", "Summarize"],
                    "tool_name": "get_system_health",
                    "arguments": {},
                }
            )
        if self.step == 2:
            return json.dumps(
                {
                    "action": "call_tool",
                    "plan": ["Check system health", "Check live telemetry", "Summarize"],
                    "tool_name": "get_system_telemetry",
                    "arguments": {},
                }
            )
        return json.dumps(
            {
                "action": "respond",
                "plan": ["Check system health", "Check live telemetry", "Summarize"],
                "reply": "Diagnostics complete: OS and live telemetry are nominal.",
            }
        )

    async def check_health(self) -> Tuple[bool, str]:
        return True, "Multi-step test LLM ready"


@pytest.mark.asyncio
async def test_milestone2_health_tools_telemetry_and_voice(test_client) -> None:
    client, _, _ = test_client

    health = (await client.get("/api/health")).json()
    assert health["milestone"] >= 2

    tools = (await client.get("/api/tools")).json()
    tool_names = {t["name"] for t in tools}
    for expected in {
        "run_approved_python",
        "browser_fetch_page",
        "browser_screenshot",
        "browser_automate",
        "get_system_telemetry",
        "list_open_windows",
        "capture_screen",
        "desktop_launch_app",
        "desktop_gui_action",
    }:
        assert expected in tool_names

    telemetry = await client.get("/api/telemetry")
    assert telemetry.status_code == 200
    tdata = telemetry.json()
    assert "cpu_percent" in tdata
    assert "ram_percent" in tdata
    assert "top_processes" in tdata

    voice = (await client.get("/api/voice/capabilities")).json()
    assert voice["wake_word"]["supported"] is True


@pytest.mark.asyncio
async def test_multistep_tool_chaining_and_max_loop_cap(tmp_path: Path) -> None:
    approved_dir = tmp_path / "docs"
    approved_dir.mkdir()
    settings = Settings(
        APPROVED_DIRECTORIES=str(approved_dir),
        DATABASE_PATH=str(tmp_path / "m2.db"),
        max_tool_calls_per_turn=3,
    )

    app = create_app(settings_override=settings, llm_override=MultiStepFakeLLM())
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            res = await client.post("/api/chat", json={"message": "Run full diagnostics"})
            assert res.status_code == 200
            data = res.json()
            assert data["status"] == "completed"
            assert [tc["tool_name"] for tc in data["tool_calls"]] == [
                "get_system_health",
                "get_system_telemetry",
            ]
            assert "Diagnostics complete" in data["reply"]

    # Verify max_tool_calls_per_turn caps runaway loops cleanly
    app_loop = create_app(
        settings_override=settings,
        llm_override=MultiStepFakeLLM(infinite_loop=True),
    )
    async with app_loop.router.lifespan_context(app_loop):
        async with AsyncClient(transport=ASGITransport(app=app_loop), base_url="http://test") as client:
            res = await client.post("/api/chat", json={"message": "Loop forever"})
            assert res.status_code == 200
            data = res.json()
            assert data["status"] == "completed"
            assert len(data["tool_calls"]) == 3


@pytest.mark.asyncio
async def test_python_sandbox_security_and_execution(tmp_path: Path, monkeypatch) -> None:
    sandbox_dir = tmp_path / "_sandbox"
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySecretThatMustNotLeak1234567890")

    # 1) AST blocks dangerous imports and eval
    for bad_code in (
        "import subprocess\nsubprocess.run(['whoami'])",
        "import os\nprint(os.environ)",
        "import socket",
        "eval('1 + 1')",
    ):
        with pytest.raises(SecurityViolationError):
            validate_python_ast(bad_code)

    # 2) Valid computation succeeds and does not leak host env secrets
    out_raw = await execute_sandboxed_python(
        code=(
            "import json, math\n"
            "from pathlib import Path\n"
            "Path('result.txt').write_text('ok', encoding='utf-8')\n"
            "print(json.dumps({'val': int(math.sqrt(81)), 'file': Path('result.txt').read_text()}))"
        ),
        sandbox_dir=sandbox_dir,
        timeout_seconds=10,
    )
    out = json.loads(out_raw)
    assert out["exit_code"] == 0
    assert '"val": 9' in out["stdout"]
    assert '"file": "ok"' in out["stdout"]

    # 3) Runtime audit hook blocks reading files outside sandbox
    outside_read = await execute_sandboxed_python(
        code="from pathlib import Path\nprint(Path(r'C:\\Windows\\win.ini').read_text())",
        sandbox_dir=sandbox_dir,
        timeout_seconds=10,
    )
    outside_res = json.loads(outside_read)
    assert outside_res["exit_code"] != 0
    assert "PermissionError" in outside_res["stderr"]

    # 4) Timeout kills infinite loops
    with pytest.raises(ToolExecutionError, match="timed out"):
        await execute_sandboxed_python(
            code="while True:\n    pass",
            sandbox_dir=sandbox_dir,
            timeout_seconds=1,
        )


@pytest.mark.asyncio
async def test_python_sandbox_approval_flow(tmp_path: Path) -> None:
    approved_dir = tmp_path / "docs"
    approved_dir.mkdir()
    settings = Settings(
        APPROVED_DIRECTORIES=str(approved_dir),
        DATABASE_PATH=str(tmp_path / "py_approval.db"),
    )
    app = create_app(settings_override=settings, llm_override=MultiStepFakeLLM())
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            chat = await client.post("/api/chat", json={"message": "Run python math"})
            assert chat.status_code == 200
            cdata = chat.json()
            assert cdata["status"] == "waiting_for_approval"
            approval_id = cdata["pending_approval"]["id"]
            assert cdata["pending_approval"]["tool_name"] == "run_approved_python"

            decide = await client.post(
                f"/api/approvals/{approval_id}/decide",
                json={"decision": "approve"},
            )
            assert decide.status_code == 200
            exec_res = decide.json()["execution"]
            assert exec_res["status"] == "completed"
            assert "42" in exec_res["reply"]


def test_browser_ssrf_and_desktop_validation() -> None:
    for bad_url in (
        "file:///C:/Windows/win.ini",
        "javascript:alert(1)",
        "http://localhost:8000/api/health",
        "http://127.0.0.1:8000",
        "http://169.254.169.254/latest/meta-data/",
        "http://192.168.1.10/admin",
    ):
        with pytest.raises(SecurityViolationError):
            validate_public_http_url(bad_url)

    assert validate_public_http_url("https://example.com") == "https://example.com"

    # Desktop bounds and blocked hotkeys
    with pytest.raises(SecurityViolationError):
        validate_gui_action(DesktopGuiActionInput(action="click", x=5000, y=500), 1920, 1080)

    with pytest.raises(SecurityViolationError):
        validate_gui_action(DesktopGuiActionInput(action="hotkey", keys=["win", "r"]), 1920, 1080)

    validate_gui_action(DesktopGuiActionInput(action="click", x=200, y=300), 1920, 1080)
    validate_gui_action(DesktopGuiActionInput(action="hotkey", keys=["ctrl", "c"]), 1920, 1080)


@pytest.mark.asyncio
async def test_screenshots_endpoint_validation(test_client) -> None:
    client, _, approved_dir = test_client

    bad_ext = await client.get("/api/screenshots/secret.txt")
    assert bad_ext.status_code == 400

    missing = await client.get("/api/screenshots/missing.png")
    assert missing.status_code == 404

    shot_dir = approved_dir / "_screenshots"
    shot_dir.mkdir(parents=True, exist_ok=True)
    (shot_dir / "ok.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    ok = await client.get("/api/screenshots/ok.png")
    assert ok.status_code == 200
    assert ok.headers["content-type"] == "image/png"
