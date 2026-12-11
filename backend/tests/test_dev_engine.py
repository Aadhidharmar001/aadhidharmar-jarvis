from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from app.agents.supervisor import parse_supervisor_json
from app.core.config import Settings
from app.core.exceptions import SecurityViolationError, ToolExecutionError
from app.execution.runner import ControlledCommandRunner
from app.main import create_app
from app.services.llm_provider import (
    GeminiProvider,
    LLMProvider,
    LLMResponse,
    LLMToolCall,
    OllamaProvider,
    OpenAIProvider,
)
from app.workspace.manager import validate_workspace_path


# ---------------------------------------------------------------------------
# Phase 1: Native Tool Calling, JSON Repair & Bounded Correction Retries
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_native_tool_calling_providers_and_json_repair(monkeypatch) -> None:
    # 1) Safe JSON repair without eval (JS string concat & trailing commas)
    malformed = (
        '```json\n{"action": "respond", "plan": ["Step 1",], '
        '"reply": "Line one\\n"\n + "Line two"}\n```'
    )
    parsed = parse_supervisor_json(malformed)
    assert parsed["action"] == "respond"
    assert parsed["reply"] == "Line one\nLine two"

    # 2) Ollama native tool_calls parsing
    class _FakeResp:
        def __init__(self, payload: Dict[str, Any], status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code
            self.text = json.dumps(payload)

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=None, response=self)

        def json(self) -> Dict[str, Any]:
            return self._payload

    async def _fake_ollama_post(self, url, json=None, **kwargs):
        return _FakeResp(
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "name": "workspace_inspect_tree",
                                "arguments": {"project_name": "demo"},
                            },
                        }
                    ],
                }
            }
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_ollama_post)
    ollama = OllamaProvider("http://localhost:11434", "llama3.2")
    o_res = await ollama.generate_with_tools(
        [{"role": "user", "content": "Inspect demo"}],
        tools=[{"type": "function", "function": {"name": "workspace_inspect_tree", "parameters": {}}}],
    )
    assert o_res.mode == "native_tool_call"
    assert o_res.tool_calls[0].name == "workspace_inspect_tree"
    assert o_res.tool_calls[0].arguments == {"project_name": "demo"}

    # 3) Gemini functionCall parsing
    async def _fake_gemini_post(self, url, params=None, json=None, **kwargs):
        return _FakeResp(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "workspace_read_file",
                                        "args": {"project_name": "demo", "path": "README.md"},
                                    }
                                }
                            ]
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_gemini_post)
    gemini = GeminiProvider("AIzaDummyKeyForTest1234567890", "gemini-2.5-flash")
    g_res = await gemini.generate_with_tools(
        [{"role": "user", "content": "Read README"}],
        tools=[{"type": "function", "function": {"name": "workspace_read_file", "parameters": {"type": "object", "properties": {}, "title": "DropMe"}}}],
    )
    assert g_res.mode == "native_tool_call"
    assert g_res.tool_calls[0].name == "workspace_read_file"
    assert g_res.tool_calls[0].arguments["path"] == "README.md"

    # 4) OpenAI tool_calls parsing
    async def _fake_openai_post(self, url, headers=None, json=None, **kwargs):
        return _FakeResp(
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_abc",
                                    "function": {
                                        "name": "get_system_health",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_openai_post)
    openai = OpenAIProvider("sk-test1234567890abcdef", "gpt-4o-mini")
    oa_res = await openai.generate_with_tools(
        [{"role": "user", "content": "Health"}],
        tools=[{"type": "function", "function": {"name": "get_system_health", "parameters": {}}}],
    )
    assert oa_res.mode == "native_tool_call"
    assert oa_res.tool_calls[0].name == "get_system_health"
    monkeypatch.undo()


class _CorrectionRetryLLM(LLMProvider):
    """First emits invalid Pydantic args via native tool calling, then corrects itself."""

    provider_name = "test-llm"
    model_name = "retry-v1"
    supports_native_tools = True

    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, messages: List[Dict[str, str]], temperature: float = 0.2) -> str:
        return "Done."

    async def generate_with_tools(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            # Invalid: missing required 'query' argument for web_search or invalid max_chars
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="read_approved_file",
                        arguments={"max_chars": 5},  # fails: missing path + max_chars < 100
                    )
                ],
                mode="native_tool_call",
            )
        if self.calls == 2:
            assert "Argument validation error" in messages[-2]["content"]
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(id="c2", name="get_system_health", arguments={})
                ],
                mode="native_tool_call",
            )
        return LLMResponse(content="Recovered after argument correction.", mode="text")

    async def check_health(self) -> Tuple[bool, str]:
        return True, "ok"


@pytest.mark.asyncio
async def test_bounded_correction_retry_on_invalid_tool_args(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    settings = Settings(
        APPROVED_DIRECTORIES=str(docs),
        WORKSPACE_ROOT=str(tmp_path / "ws"),
        DATABASE_PATH=str(tmp_path / "retry.db"),
        ENABLE_BACKGROUND_SCHEDULER=False,
    )
    app = create_app(settings_override=settings, llm_override=_CorrectionRetryLLM())
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            res = await client.post("/api/chat", json={"message": "Check health"})
            assert res.status_code == 200
            data = res.json()
            assert data["status"] == "completed"
            assert "Recovered" in data["reply"]
            assert [t["tool_name"] for t in data["tool_calls"]] == ["get_system_health"]


# ---------------------------------------------------------------------------
# Phase 2: Workspace Sandbox, Junctions, Patching & Checkpoints
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_workspace_sandbox_escapes_junctions_patches_and_checkpoints(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    ws_root = tmp_path / "workspaces"
    outside_secret = tmp_path / "outside_secret"
    outside_secret.mkdir()
    (outside_secret / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")

    settings = Settings(
        APPROVED_DIRECTORIES=str(docs),
        WORKSPACE_ROOT=str(ws_root),
        DATABASE_PATH=str(tmp_path / "ws.db"),
        ENABLE_BACKGROUND_SCHEDULER=False,
    )
    app = create_app(settings_override=settings, llm_override=_CorrectionRetryLLM())
    async with app.router.lifespan_context(app):
        wm = app.state.jarvis.workspace_manager
        proj = await wm.create_project(name="sandbox-proj", init_git=False)
        proj_root = Path(proj.root_path)

        # Path escapes blocked
        for bad in (
            "../outside_secret/secret.txt",
            "C:\\Windows\\win.ini",
            "\\\\server\\share\\file.txt",
            ".jarvis/project.json",
            "",
        ):
            with pytest.raises(SecurityViolationError):
                validate_workspace_path(bad, proj_root)

        # Windows NTFS junction / symlink escape blocked
        link_path = proj_root / "escape_link"
        created_link = False
        try:
            if os.name == "nt":
                res = subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(link_path), str(outside_secret)],
                    capture_output=True,
                )
                created_link = res.returncode == 0
            else:
                os.symlink(outside_secret, link_path)
                created_link = True
        except Exception:
            created_link = False

        if created_link:
            with pytest.raises(SecurityViolationError, match="symlink|junction"):
                validate_workspace_path("escape_link/secret.txt", proj_root)

        # Write + Patch (search_replace & unified_diff) + Checkpoint restore
        w1 = await wm.write_file("sandbox-proj", "app.py", "def add(a, b):\n    return a - b\n")
        assert w1["checkpoint_id"] is None

        # Invalid patch rejected cleanly without corrupting file
        with pytest.raises(ToolExecutionError, match="not found"):
            await wm.patch_file(
                "sandbox-proj",
                "app.py",
                search_block="nonexistent_line",
                replace_block="x",
            )

        # Valid search-replace patch creates checkpoint
        p1 = await wm.patch_file(
            "sandbox-proj",
            "app.py",
            search_block="    return a - b",
            replace_block="    return a + b",
        )
        assert p1["checkpoint_id"] is not None
        assert "return a + b" in (proj_root / "app.py").read_text(encoding="utf-8")

        # Valid unified diff patch
        p2 = await wm.patch_file(
            "sandbox-proj",
            "app.py",
            unified_diff=(
                "--- a/app.py\n"
                "+++ b/app.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def add(a, b):\n"
                "-    return a + b\n"
                "+    return int(a) + int(b)\n"
            ),
        )
        assert p2["checkpoint_id"] is not None
        assert "int(a) + int(b)" in (proj_root / "app.py").read_text(encoding="utf-8")

        # Restore checkpoint p1 (back to a - b)
        await wm.restore_checkpoint("sandbox-proj", p1["checkpoint_id"])
        assert "return a - b" in (proj_root / "app.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Phase 3: Controlled Execution Engine Security, Timeout & Env Sanitization
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_controlled_runner_security_sanitization_and_timeouts(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaMustNeverLeakToWorkspace123456")
    monkeypatch.setenv("JARVIS_API_TOKEN", "secret-token-must-never-leak")
    proj = tmp_path / "proj"
    proj.mkdir()

    settings = Settings(
        WORKSPACE_ROOT=str(tmp_path),
        COMMAND_EXECUTION_TIMEOUT_SECONDS=5,
    )
    runner = ControlledCommandRunner(settings)

    # Malicious commands & args blocked
    with pytest.raises(SecurityViolationError):
        await runner.run_python(proj, script_path="a.py", args=["; whoami"])
    with pytest.raises(SecurityViolationError):
        await runner.run_python(proj, script_path="a.py", args=["-c", "import os"])
    with pytest.raises(SecurityViolationError):
        await runner.run_python(proj, module="os")
    with pytest.raises(SecurityViolationError):
        await runner.run_python(proj, script_path="a.py", args=["C:\\Windows\\win.ini"])
    with pytest.raises(SecurityViolationError):
        await runner.run_git(proj, subcommand="clean", args=["-fdx"])
    with pytest.raises(SecurityViolationError):
        await runner.install_packages(proj, packages=["https://evil.example/bad.whl"])
    with pytest.raises(SecurityViolationError):
        await runner.install_packages(proj, packages=["--index-url=https://evil.example"])

    # Environment sanitization verified
    (proj / "check_env.py").write_text(
        "import os; print('GEMINI:', os.environ.get('GEMINI_API_KEY')); print('TOKEN:', os.environ.get('JARVIS_API_TOKEN'))",
        encoding="utf-8",
    )
    env_res = await runner.run_python(proj, script_path="check_env.py")
    assert env_res["exit_code"] == 0
    assert "GEMINI: None" in env_res["stdout"]
    assert "TOKEN: None" in env_res["stdout"]

    # Timeout cleanly kills runaway process
    (proj / "hang.py").write_text("import time\nwhile True:\n    time.sleep(0.2)\n", encoding="utf-8")
    t_res = await runner.run_python(proj, script_path="hang.py", timeout_seconds=1)
    assert t_res["timed_out"] is True
    assert t_res["exit_code"] == -1


# ---------------------------------------------------------------------------
# Phase 5 & 6: Autonomy, Sensitive Approval Replay & Hybrid Model Router
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_workspace_autonomy_approval_replay_and_hybrid_router(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    ws_root = tmp_path / "workspaces"
    settings = Settings(
        APPROVED_DIRECTORIES=str(docs),
        WORKSPACE_ROOT=str(ws_root),
        DATABASE_PATH=str(tmp_path / "autonomy.db"),
        GEMINI_API_KEY="AIzaTestCloudKey1234567890abcdef",
        MODEL_ROUTING_MODE="hybrid_auto",
        CLOUD_ROUTING_ENABLED=True,
        CLOUD_DAILY_TOKEN_BUDGET=1000,
        ENABLE_BACKGROUND_SCHEDULER=False,
    )
    app = create_app(settings_override=settings)
    async with app.router.lifespan_context(app):
        c = app.state.jarvis
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1) Create manual project -> workspace_write_file requires approval
            manual = (
                await client.post(
                    "/api/projects",
                    json={"name": "manual-proj", "autonomy_mode": "manual", "init_git": False},
                )
            ).json()
            assert manual["autonomy_mode"] == "manual"

            conv = await c.db.create_conversation(title="Autonomy test")
            task = await c.db.create_task(conv.id, "Test manual approval")

            with pytest.raises(Exception) as exc_info:
                await c.tool_registry.execute(
                    tool_name="workspace_write_file",
                    raw_arguments={"project_name": "manual-proj", "path": "hello.txt", "content": "hi"},
                    actor="test",
                    task_id=task.id,
                    conversation_id=conv.id,
                )
            approval_id = exc_info.value.approval_id  # ApprovalRequiredError

            d1 = await client.post(f"/api/approvals/{approval_id}/decide", json={"decision": "approve"})
            assert d1.status_code == 200

            # 2) Toggle project to authorized_workspace -> edit executes autonomously without approval
            upd = await client.patch(
                f"/api/projects/{manual['id']}",
                json={"autonomy_mode": "authorized_workspace"},
            )
            assert upd.status_code == 200
            assert upd.json()["autonomy_mode"] == "authorized_workspace"

            out = await c.tool_registry.execute(
                tool_name="workspace_write_file",
                raw_arguments={"project_name": "manual-proj", "path": "auto.txt", "content": "autonomous!"},
                actor="test",
                task_id=task.id,
                conversation_id=conv.id,
            )
            assert "auto.txt" in out

            # Sensitive delete STILL requires approval even in authorized_workspace!
            with pytest.raises(Exception) as del_exc:
                await c.tool_registry.execute(
                    tool_name="workspace_delete_file",
                    raw_arguments={"project_name": "manual-proj", "path": "auto.txt"},
                    actor="test",
                    task_id=task.id,
                    conversation_id=conv.id,
                )
            assert hasattr(del_exc.value, "approval_id")

            # Verify audit log recorded autonomous execution
            audit = (await client.get("/api/audit")).json()
            assert any(
                a["tool_name"] == "workspace_write_file" and a["decision"] == "allowed_autonomous"
                for a in audit
            )

            # 3) Hybrid Model Router privacy, secret, and budget guards
            # Private project stays local
            r_priv = await c.select_llm_for_task(
                task_complexity="complex_dev",
                private_local_only=True,
                messages=[{"role": "user", "content": "Build app"}],
            )
            assert r_priv.used_cloud is False

            # Secret in prompt stays local
            r_sec = await c.select_llm_for_task(
                task_complexity="complex_dev",
                private_local_only=False,
                messages=[{"role": "user", "content": "Use sk-secretkey1234567890abcd"}],
            )
            assert r_sec.used_cloud is False

            # Non-private complex_dev within budget routes to cloud Gemini
            r_cloud = await c.select_llm_for_task(
                task_complexity="complex_dev",
                private_local_only=False,
                messages=[{"role": "user", "content": "Design modular FastAPI architecture"}],
            )
            assert r_cloud.used_cloud is True
            assert r_cloud.provider_name == "gemini"

            # Exhaust daily cloud token budget -> falls back to local Ollama
            await c.model_router.record_tokens("gemini", 1500)
            r_budget = await c.select_llm_for_task(
                task_complexity="complex_dev",
                private_local_only=False,
                messages=[{"role": "user", "content": "Design modular FastAPI architecture"}],
            )
            assert r_budget.used_cloud is False
            assert r_budget.provider_name == "ollama"


@pytest.mark.asyncio
async def test_approval_replay_blocked_via_api(test_client) -> None:
    client, _, _ = test_client
    chat = await client.post("/api/chat", json={"message": "Write note"})
    ap_id = chat.json()["pending_approval"]["id"]

    first = await client.post(f"/api/approvals/{ap_id}/decide", json={"decision": "approve"})
    assert first.status_code == 200

    replay = await client.post(f"/api/approvals/{ap_id}/decide", json={"decision": "approve"})
    assert replay.status_code == 409


# ---------------------------------------------------------------------------
# Phase 8: Real End-to-End Autonomous FastAPI Task App Build & Debug Recovery
# ---------------------------------------------------------------------------


class _FastApiDevAgentLLM(LLMProvider):
    """
    Drives the real DevAgent through building a FastAPI + SQLite Task Management app,
    deliberately introducing a bug on the first pass so real pytest fails,
    then reading the failure, patching the bug, re-running pytest, and verifying uvicorn startup.
    """

    provider_name = "test-llm"
    model_name = "dev-engineer-v1"
    supports_native_tools = True

    def __init__(self, project_name: str) -> None:
        self.project_name = project_name
        self.step = 0

    async def generate(self, messages: List[Dict[str, str]], temperature: float = 0.2) -> str:
        return "Completed."

    async def generate_with_tools(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        self.step += 1

        if self.step == 1:
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="s1",
                        name="workspace_write_file",
                        arguments={
                            "project_name": self.project_name,
                            "path": "app/__init__.py",
                            "content": "",
                        },
                    )
                ],
                mode="native_tool_call",
            )
        if self.step == 2:
            # Write app/main.py WITH AN INTENTIONAL BUG (POST returns 200 instead of 201 and status field wrong)
            buggy_app = '''from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

DB_PATH = Path(__file__).resolve().parent.parent / "tasks.db"

app = FastAPI(title="Task Manager API")


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            completed INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.commit()
    return conn


class TaskCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)


class TaskUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=200)
    completed: Optional[bool] = None


class TaskOut(BaseModel):
    id: int
    title: str
    completed: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/tasks", response_model=TaskOut, status_code=200)
def create_task(payload: TaskCreate) -> TaskOut:
    with get_conn() as conn:
        cur = conn.execute("INSERT INTO tasks (title, completed) VALUES (?, 0)", (payload.title,))
        tid = cur.lastrowid
        row = conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone()
        return TaskOut(id=row["id"], title=row["title"], completed=bool(row["completed"]))


@app.get("/tasks", response_model=List[TaskOut])
def list_tasks() -> List[TaskOut]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM tasks ORDER BY id ASC").fetchall()
        return [TaskOut(id=r["id"], title=r["title"], completed=bool(r["completed"])) for r in rows]


@app.patch("/tasks/{task_id}", response_model=TaskOut)
def update_task(task_id: int, payload: TaskUpdate) -> TaskOut:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Task not found")
        new_title = payload.title if payload.title is not None else row["title"]
        new_comp = int(payload.completed) if payload.completed is not None else row["completed"]
        conn.execute("UPDATE tasks SET title = ?, completed = ? WHERE id = ?", (new_title, new_comp, task_id))
        updated = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return TaskOut(id=updated["id"], title=updated["title"], completed=bool(updated["completed"]))


@app.delete("/tasks/{task_id}")
def delete_task(task_id: int) -> dict:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Task not found")
        return {"deleted": True, "id": task_id}
'''
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="s2",
                        name="workspace_write_file",
                        arguments={
                            "project_name": self.project_name,
                            "path": "app/main.py",
                            "content": buggy_app,
                        },
                    )
                ],
                mode="native_tool_call",
            )
        if self.step == 3:
            tests_code = '''from pathlib import Path
from fastapi.testclient import TestClient

from app import main


def test_task_crud_and_validation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "test_tasks.db")
    client = TestClient(main.app)

    assert client.get("/health").json() == {"status": "ok"}

    # Validation check
    bad = client.post("/tasks", json={"title": ""})
    assert bad.status_code == 422

    # Expect 201 Created
    created = client.post("/tasks", json={"title": "Build JARVIS"})
    assert created.status_code == 201
    tid = created.json()["id"]

    listed = client.get("/tasks").json()
    assert len(listed) == 1

    patched = client.patch(f"/tasks/{tid}", json={"completed": True})
    assert patched.status_code == 200
    assert patched.json()["completed"] is True

    deleted = client.delete(f"/tasks/{tid}")
    assert deleted.status_code == 200
'''
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="s3",
                        name="workspace_write_file",
                        arguments={
                            "project_name": self.project_name,
                            "path": "tests/test_tasks.py",
                            "content": tests_code,
                        },
                    )
                ],
                mode="native_tool_call",
            )
        if self.step == 4:
            readme = "# Task Manager API\n\nFastAPI + SQLite REST service.\n\nRun tests: `pytest -v`\n"
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="s4",
                        name="workspace_write_file",
                        arguments={
                            "project_name": self.project_name,
                            "path": "README.md",
                            "content": readme,
                        },
                    )
                ],
                mode="native_tool_call",
            )
        if self.step == 5:
            # Run real pytest -> WILL FAIL (200 != 201)
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="s5",
                        name="workspace_run_pytest",
                        arguments={"project_name": self.project_name},
                    )
                ],
                mode="native_tool_call",
            )
        if self.step == 6:
            # Verify real pytest failure was fed back to the agent!
            assert any("200 == 201" in str(m.get("content", "")) for m in messages)
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="s6",
                        name="workspace_patch_file",
                        arguments={
                            "project_name": self.project_name,
                            "path": "app/main.py",
                            "search_block": '@app.post("/tasks", response_model=TaskOut, status_code=200)',
                            "replace_block": '@app.post("/tasks", response_model=TaskOut, status_code=201)',
                        },
                    )
                ],
                mode="native_tool_call",
            )
        if self.step == 7:
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="s7",
                        name="workspace_run_pytest",
                        arguments={"project_name": self.project_name},
                    )
                ],
                mode="native_tool_call",
            )
        if self.step == 8:
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="s8",
                        name="workspace_run_ruff",
                        arguments={"project_name": self.project_name, "subcommand": "check"},
                    )
                ],
                mode="native_tool_call",
            )
        if self.step == 9:
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="s9",
                        name="workspace_verify_app",
                        arguments={
                            "project_name": self.project_name,
                            "app_target": "app.main:app",
                            "probe_path": "/health",
                        },
                    )
                ],
                mode="native_tool_call",
            )
        return LLMResponse(
            content=(
                "Built, tested, debugged, and verified Task Manager FastAPI application in workspace: "
                "all pytest tests pass and uvicorn startup probe succeeded."
            ),
            mode="text",
        )

    async def check_health(self) -> Tuple[bool, str]:
        return True, "ok"


@pytest.mark.asyncio
async def test_e2e_autonomous_fastapi_project_build_debug_and_verify(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    ws_root = tmp_path / "workspaces"
    proj_name = "task-manager-api"

    settings = Settings(
        APPROVED_DIRECTORIES=str(docs),
        WORKSPACE_ROOT=str(ws_root),
        DATABASE_PATH=str(tmp_path / "e2e_dev.db"),
        ENABLE_BACKGROUND_SCHEDULER=False,
    )
    llm = _FastApiDevAgentLLM(proj_name)
    app = create_app(settings_override=settings, llm_override=llm)

    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            proj = (
                await client.post(
                    "/api/projects",
                    json={
                        "name": proj_name,
                        "description": "FastAPI SQLite task manager",
                        "autonomy_mode": "authorized_workspace",
                        "private_local_only": True,
                        "init_git": True,
                    },
                )
            ).json()

            run_resp = await client.post(
                f"/api/projects/{proj['id']}/develop",
                json={
                    "goal": "Build a complete Python FastAPI task management application with SQLite, REST APIs, input validation, tests and a README."
                },
            )
            assert run_resp.status_code == 200
            initial_run = run_resp.json()
            assert initial_run["id"]
            assert initial_run["status"] in ("queued", "running", "waiting_for_approval", "completed")

            # Poll durable background DevRun; approve code-execution steps paused by Windows non-isolated safety gate
            import asyncio

            run = initial_run
            approved_ids = set()
            for _ in range(120):
                run = (await client.get(f"/api/dev-runs/{initial_run['id']}")).json()
                if run["status"] == "waiting_for_approval":
                    pending = (await client.get("/api/approvals?status=pending")).json()
                    for ap in pending:
                        if ap["task_id"] == run["task_id"] and ap["id"] not in approved_ids:
                            approved_ids.add(ap["id"])
                            dec = await client.post(
                                f"/api/approvals/{ap['id']}/decide",
                                json={"decision": "approve", "reason": "Verified code inspection"},
                            )
                            assert dec.status_code == 200
                elif run["status"] in ("completed", "failed", "cancelled", "interrupted"):
                    break
                await asyncio.sleep(0.15)

            assert run["status"] == "completed"
            assert len(approved_ids) >= 2  # pytest/ruff/verify_app required human approval on bare Windows host!
            assert run["debug_attempts"] == 1  # Recovered from 1 real pytest failure!
            assert run["test_results"]["all_passed"] is True
            assert run["test_results"]["passed"] == 1
            assert run["app_verified"] is True
            assert set(run["files_modified"]) >= {
                "app/__init__.py",
                "app/main.py",
                "tests/test_tasks.py",
                "README.md",
            }
            assert any(c["tool"] == "workspace_verify_app" and c["exit_code"] == 0 for c in run["commands_executed"])

            # Verify project details endpoint reflects real workspace state
            details = (await client.get(f"/api/projects/{proj['id']}")).json()
            assert details["project"]["last_test_status"] == "passed"
            tree_paths = {e["path"] for e in details["tree"]}
            assert {"app/main.py", "tests/test_tasks.py", "README.md"} <= tree_paths
