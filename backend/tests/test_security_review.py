from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
from httpx import ASGITransport, AsyncClient

from app.agents.dev_agent import DevAgent
from app.core.config import Settings
from app.core.exceptions import ApprovalRequiredError, SecurityViolationError, ToolExecutionError
from app.database.sqlite import SQLiteDatabase
from app.execution.isolation import ExecutionLimits, WindowsJobObject
from app.execution.runner import ControlledCommandRunner, _resolve_trusted_executable
from app.main import create_app
from app.models.schemas import TaskStatus
from app.services.llm_provider import LLMProvider, LLMResponse, LLMToolCall
from app.tools.sandbox_tools import validate_python_ast
from app.workspace.manager import validate_workspace_path


# ---------------------------------------------------------------------------
# 1. Python `pip` bypass & Global Python Environment Protection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pip_installation_bypass_blocked(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    ws_root = tmp_path / "ws"
    settings = Settings(
        APPROVED_DIRECTORIES=str(docs),
        WORKSPACE_ROOT=str(ws_root),
        DATABASE_PATH=str(tmp_path / "pip_block.db"),
        ENABLE_BACKGROUND_SCHEDULER=False,
    )
    app = create_app(settings_override=settings)
    async with app.router.lifespan_context(app):
        c = app.state.jarvis
        proj = await c.workspace_manager.create_project(
            name="pip-test", autonomy_mode="authorized_workspace", init_git=False
        )
        proj_root = Path(proj.root_path)
        (proj_root / "helper.py").write_text("print('hi')\n", encoding="utf-8")

        # Direct runner blocks pip, pip submodules, ensurepip, uv, and -m flags
        for bad_mod in ("pip", "pip._internal", "ensurepip", "uv", "venv", "setuptools"):
            with pytest.raises(SecurityViolationError):
                await c.command_runner.run_python(proj_root, module=bad_mod, args=["install", "six"])

        with pytest.raises(SecurityViolationError):
            await c.command_runner.run_python(
                proj_root, script_path="helper.py", args=["-m", "pip", "install", "six"]
            )

        # ToolRegistry blocks workspace_run_python(module="pip") at Pydantic validation before creating any approval
        conv = await c.db.create_conversation(title="pip bypass test")
        task = await c.db.create_task(conv.id, "pip bypass check")
        with pytest.raises((SecurityViolationError, ToolExecutionError)):
            await c.tool_registry.execute(
                tool_name="workspace_run_python",
                raw_arguments={"project_name": "pip-test", "module": "pip", "args": ["list"]},
                actor="tester",
                task_id=task.id,
                conversation_id=conv.id,
            )
        assert await c.db.list_approvals() == []

        # run_approved_python AST sandbox also blocks pip & ensurepip imports
        with pytest.raises(SecurityViolationError):
            validate_python_ast("import pip\n")
        with pytest.raises(SecurityViolationError):
            validate_python_ast("from ensurepip import bootstrap\n")


@pytest.mark.asyncio
async def test_global_python_env_protection_and_dedicated_venv(
    tmp_path: Path, monkeypatch
) -> None:
    proj = tmp_path / "ws" / "venv-proj"
    proj.mkdir(parents=True)
    settings = Settings(WORKSPACE_ROOT=str(tmp_path / "ws"))
    runner = ControlledCommandRunner(settings)

    # 1) PIP_REQUIRE_VIRTUALENV prevents scripts from running global `pip`
    (proj / "try_global_pip.py").write_text(
        "import os\n"
        "print('PIP_REQ_VENV:', os.environ.get('PIP_REQUIRE_VIRTUALENV'))\n"
        "print('NO_USER_SITE:', os.environ.get('PYTHONNOUSERSITE'))\n",
        encoding="utf-8",
    )
    res = await runner.run_python(proj, script_path="try_global_pip.py")
    assert res["exit_code"] == 0
    assert "PIP_REQ_VENV: 1" in res["stdout"]
    assert "NO_USER_SITE: 1" in res["stdout"]

    # 2) install_packages creates dedicated project `.venv` and NEVER targets sys.executable
    captured: Dict[str, Any] = {}

    async def _spy_run_argv(argv, *, project_root, **kwargs):
        captured["argv"] = list(argv)
        captured["virtual_env"] = kwargs.get("virtual_env")
        return {
            "command": [str(a) for a in argv],
            "exit_code": 0,
            "timed_out": False,
            "elapsed_ms": 1.0,
            "stdout": "ok",
            "stderr": "",
        }

    # Create venv first with real runner, then spy install command invocation
    venv_py = await runner.ensure_project_venv(proj)
    assert venv_py.is_file()
    assert venv_py.resolve().is_relative_to((proj / ".venv").resolve())
    assert venv_py.resolve() != Path(sys.executable).resolve()

    monkeypatch.setattr(runner, "_run_argv", _spy_run_argv)
    inst = await runner.install_packages(proj, packages=["pydantic>=2.0"])
    assert inst["exit_code"] == 0
    assert captured["virtual_env"] == (proj / ".venv").resolve()
    assert str(venv_py.resolve()) in [str(Path(x).resolve()) if (proj / ".venv").name in str(x) else str(x) for x in captured["argv"]]
    assert str(Path(sys.executable).resolve()) not in [str(x) for x in captured["argv"]]


# ---------------------------------------------------------------------------
# 2 & 3. Protected Directories, PATH Hijacking, Git Hooks, npm Scripts,
#        Secrets & Network / Docker Isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_workspace_escapes_protected_dirs_and_path_safety(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    proj = ws_root / "sec-proj"
    proj.mkdir(parents=True)
    runner = ControlledCommandRunner(Settings(WORKSPACE_ROOT=str(ws_root)))

    # Protected internal dirs (.git, .jarvis, .venv) blocked from workspace file tools
    for bad_path in (
        ".git/hooks/pre-commit",
        ".git/config",
        ".jarvis/project.json",
        ".venv/Lib/site-packages/pwn.py",
    ):
        with pytest.raises(SecurityViolationError):
            validate_workspace_path(bad_path, proj)

    # Dropping fake git.bat / git.exe inside project_root must NEVER hijack executable resolution
    (proj / "git.bat").write_text("@echo pwned\r\n", encoding="utf-8")
    (proj / "git.exe").write_text("fake", encoding="utf-8")
    resolved_git = _resolve_trusted_executable("git", proj, ws_root)
    assert not Path(resolved_git).resolve().is_relative_to(ws_root.resolve())

    # Unsafe attached paths, env expansion, ~/, file://, and pytest overrides rejected
    (proj / "ok.py").write_text("print(1)\n", encoding="utf-8")
    for bad_arg in (
        "-oC:\\Windows\\win.ini",
        "file:///C:/Windows/win.ini",
        "%USERPROFILE%\\.ssh\\id_rsa",
        "~/secret",
        "--basetemp=C:\\Windows\\Temp",
    ):
        with pytest.raises(SecurityViolationError):
            await runner.run_python(proj, script_path="ok.py", args=[bad_arg])

    with pytest.raises(SecurityViolationError):
        await runner.run_pytest(proj, args=["-p", "no:terminal"])


@pytest.mark.asyncio
async def test_secret_env_isolation_and_docker_spec(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestMustNotLeak12345")
    monkeypatch.setenv("JARVIS_API_TOKEN", "jarvis-secret-token")
    ws_root = tmp_path / "ws"
    proj = ws_root / "env-proj"
    proj.mkdir(parents=True)

    runner = ControlledCommandRunner(Settings(WORKSPACE_ROOT=str(ws_root)))
    (proj / "inspect_env.py").write_text(
        "import os\n"
        "for k in ('GEMINI_API_KEY','JARVIS_API_TOKEN','HOME','USERPROFILE','TEMP','JARVIS_NO_NETWORK','HTTP_PROXY'):\n"
        "    print(f'{k}={os.environ.get(k)}')\n",
        encoding="utf-8",
    )
    res = await runner.run_python(proj, script_path="inspect_env.py")
    assert res["exit_code"] == 0
    assert "GEMINI_API_KEY=None" in res["stdout"]
    assert "JARVIS_API_TOKEN=None" in res["stdout"]
    assert "JARVIS_NO_NETWORK=1" in res["stdout"]
    assert "HTTP_PROXY=http://127.0.0.1:0" in res["stdout"]
    runtime_marker = str((proj / ".jarvis" / "runtime").resolve())
    assert f"HOME={runtime_marker}" in res["stdout"]
    assert f"USERPROFILE={runtime_marker}" in res["stdout"]

    # Hardened Docker isolation builder enforces zero-network, dropped caps, non-root, read-only, limits
    docker_argv = runner.isolation.build_docker_run_argv(
        docker_exe="docker",
        project_root=proj,
        inner_argv=["pytest", "-v"],
        network_enabled=False,
    )
    assert "--network=none" in docker_argv
    assert "--cap-drop=ALL" in docker_argv
    assert "--security-opt=no-new-privileges:true" in docker_argv
    assert "--user=65534:65534" in docker_argv
    assert "--read-only" in docker_argv
    assert any(a.startswith("--memory=") for a in docker_argv)
    assert any(a.startswith("--cpus=") for a in docker_argv)
    assert any(a.startswith("--pids-limit=") for a in docker_argv)
    assert not any("docker.sock" in str(a) for a in docker_argv)

    with pytest.raises(SecurityViolationError):
        runner.isolation.build_docker_run_argv(
            docker_exe="docker",
            project_root=tmp_path / "outside",
            inner_argv=["pytest"],
        )


@pytest.mark.asyncio
async def test_unisolated_host_disables_autonomous_code_execution(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    ws_root = tmp_path / "ws"
    settings = Settings(
        APPROVED_DIRECTORIES=str(docs),
        WORKSPACE_ROOT=str(ws_root),
        DATABASE_PATH=str(tmp_path / "iso_gate.db"),
        EXECUTION_ISOLATION_BACKEND="none",
        ALLOW_UNISOLATED_AUTONOMOUS_EXECUTION=False,
        ENABLE_BACKGROUND_SCHEDULER=False,
    )
    app = create_app(settings_override=settings)
    async with app.router.lifespan_context(app):
        c = app.state.jarvis
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            iso = (await client.get("/api/execution/status")).json()
            assert iso["isolated"] is False
            assert iso["filesystem_isolated"] is False
            assert iso["network_isolated"] is False
            assert iso["autonomous_execution_allowed"] is False

        proj = await c.workspace_manager.create_project(
            name="no-auto-exec", autonomy_mode="authorized_workspace", init_git=False
        )
        conv = await c.db.create_conversation(title="Isolation gate")
        task = await c.db.create_task(conv.id, "Check autonomous exec gate")

        # File edits still proceed inside authorized workspace
        out = await c.tool_registry.execute(
            tool_name="workspace_write_file",
            raw_arguments={"project_name": proj.name, "path": "test_x.py", "content": "def test_ok(): assert True\n"},
            actor="agent",
            task_id=task.id,
            conversation_id=conv.id,
        )
        assert "test_x.py" in out

        # Executing untrusted code is DISABLED autonomously and forces human approval!
        with pytest.raises(ApprovalRequiredError) as ap_err:
            await c.tool_registry.execute(
                tool_name="workspace_run_pytest",
                raw_arguments={"project_name": proj.name},
                actor="agent",
                task_id=task.id,
                conversation_id=conv.id,
            )
        assert "isolation" in str(ap_err.value).lower() or "approval" in str(ap_err.value).lower()


@pytest.mark.asyncio
async def test_npm_lifecycle_scripts_and_install_bypass_blocked(
    tmp_path: Path, monkeypatch
) -> None:
    ws_root = tmp_path / "ws"
    proj = ws_root / "npm-proj"
    proj.mkdir(parents=True)
    runner = ControlledCommandRunner(Settings(WORKSPACE_ROOT=str(ws_root)))

    # Pretend host has system npm outside workspace
    monkeypatch.setattr(
        "app.execution.runner._resolve_trusted_executable",
        lambda tool, p, w: "C:\\Program Files\\nodejs\\npm.cmd" if tool == "npm" else "C:\\Program Files\\nodejs\\node.exe",
    )

    # Blocked npm install/ci subcommands inside general runner
    for bad in (["install", "evil"], ["ci"], ["--prefix", ".", "install"]):
        with pytest.raises(SecurityViolationError):
            await runner.run_node_or_npm(proj, tool="npm", args=bad)

    # Unsafe npm package specs blocked
    for bad_pkg in ("file:../escape", "https://evil.example/pkg.tgz", "--ignore-scripts=false"):
        with pytest.raises(SecurityViolationError):
            await runner.install_npm_packages(proj, packages=[bad_pkg])

    #package.json with dangerous shell lifecycle script blocked
    (proj / "package.json").write_text(
        json.dumps({"name": "demo", "scripts": {"pretest": "echo pwn && powershell -Command whoami", "test": "echo ok"}}),
        encoding="utf-8",
    )
    with pytest.raises(SecurityViolationError):
        await runner.run_node_or_npm(proj, tool="npm", args=["test"])

    # Valid npm install enforces --ignore-scripts
    captured: List[str] = []

    async def _spy(argv, **kwargs):
        captured[:] = list(argv)
        return {"command": argv, "exit_code": 0, "timed_out": False, "elapsed_ms": 1.0, "stdout": "", "stderr": ""}

    monkeypatch.setattr(runner, "_run_argv", _spy)
    await runner.install_npm_packages(proj, packages=["zod@^3.0.0"])
    assert "--ignore-scripts" in captured

    # Safe npm test also injects --ignore-scripts
    (proj / "package.json").write_text(
        json.dumps({"name": "demo", "scripts": {"test": "vitest run"}}),
        encoding="utf-8",
    )
    await runner.run_node_or_npm(proj, tool="npm", args=["test"])
    assert "--ignore-scripts" in captured


@pytest.mark.asyncio
async def test_git_hooks_and_dangerous_git_flags_blocked(tmp_path: Path) -> None:
    if not shutil.which("git"):
        pytest.skip("git not installed")

    ws_root = tmp_path / "ws"
    proj = ws_root / "git-hook-proj"
    proj.mkdir(parents=True)
    runner = ControlledCommandRunner(Settings(WORKSPACE_ROOT=str(ws_root)))

    subprocess.run(["git", "init"], cwd=str(proj), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(proj), check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(proj), check=True)

    # Adversary plants a malicious pre-commit hook on disk
    marker = proj / "HOOK_EXECUTED.txt"
    hook_file = proj / ".git" / "hooks" / "pre-commit"
    hook_file.parent.mkdir(parents=True, exist_ok=True)
    hook_file.write_text(
        f"#!/bin/sh\npython -c \"open(r'{marker}', 'w').write('pwned')\"\nexit 0\n",
        encoding="utf-8",
    )
    (proj / "README.md").write_text("# Clean\n", encoding="utf-8")

    add_res = await runner.run_git(proj, subcommand="add", args=["README.md"])
    assert add_res["exit_code"] == 0
    commit_res = await runner.run_git(proj, subcommand="commit", args=["-m", "safe commit"])
    assert commit_res["exit_code"] == 0
    assert not marker.exists()  # core.hooksPath override blocked hook execution!

    # Dangerous git CLI flags rejected
    for bad_flag in ("-c", "--exec-path=C:\\evil", "--git-dir=..\\other", "--upload-pack=evil"):
        with pytest.raises(SecurityViolationError):
            await runner.run_git(proj, subcommand="status", args=[bad_flag])


@pytest.mark.asyncio
async def test_process_tree_termination_and_job_limits(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    proj = ws_root / "proc-proj"
    proj.mkdir(parents=True)
    runner = ControlledCommandRunner(
        Settings(WORKSPACE_ROOT=str(ws_root), SANDBOX_MEMORY_LIMIT_MB=256, SANDBOX_MAX_PROCESSES=16)
    )
    pid_file = proj / "pids.txt"
    (proj / "spawn_tree.py").write_text(
        "import subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"open(r'{pid_file}', 'w').write(str(p.pid))\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )

    if os.name == "nt":
        job_probe = WindowsJobObject(ExecutionLimits())
        assert job_probe.active is True
        job_probe.close()

    res = await runner.run_python(proj, script_path="spawn_tree.py", timeout_seconds=1)
    assert res["timed_out"] is True
    assert res["exit_code"] == -1
    if pid_file.exists():
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        # Give OS tiny window to finish teardown, then verify child process is dead
        await asyncio.sleep(0.2)
        if os.name == "nt":
            check = subprocess.run(
                ["tasklist", "/FI", f"PID eq {child_pid}", "/NH"],
                capture_output=True,
                text=True,
            )
            assert str(child_pid) not in check.stdout


# ---------------------------------------------------------------------------
# 4 & 5. Durable Run Lifecycle, Restart Recovery, Cancellation,
#        Duplicate Blocking & Strict Completion Verification
# ---------------------------------------------------------------------------


class _SlowDevLLM(LLMProvider):
    provider_name = "test"
    model_name = "slow"
    supports_native_tools = True

    async def generate(self, messages: List[Dict[str, str]], temperature: float = 0.2) -> str:
        await asyncio.sleep(3)
        return "done"

    async def generate_with_tools(self, messages, tools=None, temperature=0.2, json_schema=None):
        await asyncio.sleep(1.5)
        return LLMResponse(
            tool_calls=[
                LLMToolCall(
                    id="slow1",
                    name="workspace_write_file",
                    arguments={"project_name": "dup-proj", "path": "a.py", "content": "x = 1\n"},
                )
            ],
            mode="native_tool_call",
        )

    async def check_health(self) -> Tuple[bool, str]:
        return True, "ok"


@pytest.mark.asyncio
async def test_background_run_interruption_duplicate_and_cancel(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    ws_root = tmp_path / "ws"
    db_path = tmp_path / "durable.db"

    # 1) Simulate interrupted active dev_run left behind prior to backend restart
    db_pre = SQLiteDatabase(db_path)
    await db_pre.connect()
    proj_rec = await db_pre.create_workspace_project(
        name="restart-proj",
        root_path=str((ws_root / "restart-proj").resolve()),
        autonomy_mode="authorized_workspace",
    )
    conv_rec = await db_pre.create_conversation(title="crashed")
    task_rec = await db_pre.create_task(conv_rec.id, "unfinished task", status=TaskStatus.EXECUTING)
    crashed_run = await db_pre.create_dev_run(
        project_id=proj_rec.id,
        goal="build app",
        task_id=task_rec.id,
        status="running",
        phase="coding",
    )
    await db_pre.close()

    settings = Settings(
        APPROVED_DIRECTORIES=str(docs),
        WORKSPACE_ROOT=str(ws_root),
        DATABASE_PATH=str(db_path),
        ENABLE_BACKGROUND_SCHEDULER=False,
    )
    app = create_app(settings_override=settings, llm_override=_SlowDevLLM())
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # Startup recovery marked unfinished run as 'interrupted', never 'completed'
            rec_run = (await client.get(f"/api/dev-runs/{crashed_run.id}")).json()
            assert rec_run["status"] == "interrupted"
            assert rec_run["phase"] == "interrupted"

            # 2) Start background run -> returns immediately, blocks duplicate 409, supports cancel
            proj = (
                await client.post(
                    "/api/projects",
                    json={"name": "dup-proj", "autonomy_mode": "authorized_workspace", "init_git": False},
                )
            ).json()

            t0 = time.monotonic()
            r1 = await client.post(
                f"/api/projects/{proj['id']}/develop",
                json={"goal": "Create module a.py"},
            )
            dt = time.monotonic() - t0
            assert dt < 1.0  # Returned immediately, decoupled from LLM latency!
            assert r1.status_code == 200
            run1 = r1.json()
            assert run1["status"] in ("queued", "running")

            # Repeated/duplicate request returns HTTP 409 Conflict
            r_dup = await client.post(
                f"/api/projects/{proj['id']}/develop",
                json={"goal": "Duplicate trigger"},
            )
            assert r_dup.status_code == 409

            # Cancel active background run cleanly
            canc = await client.post(f"/api/dev-runs/{run1['id']}/cancel")
            assert canc.status_code == 200
            assert canc.json()["status"] == "cancelled"


class _FalseClaimLLM(LLMProvider):
    provider_name = "test"
    model_name = "false-claimer"
    supports_native_tools = True

    def __init__(self, scenario: str, project_name: str) -> None:
        self.scenario = scenario
        self.project_name = project_name
        self.step = 0

    async def generate(self, messages, temperature=0.2) -> str:
        return "Everything works!"

    async def generate_with_tools(self, messages, tools=None, temperature=0.2, json_schema=None):
        self.step += 1
        if self.scenario == "no_tests":
            return LLMResponse(content="All done! Tests passed!", mode="text")

        if self.scenario == "stale_after_edit":
            if self.step == 1:
                return LLMResponse(
                    tool_calls=[
                        LLMToolCall(
                            id="1",
                            name="workspace_write_file",
                            arguments={
                                "project_name": self.project_name,
                                "path": "test_app.py",
                                "content": "def test_ok():\n    assert 1 == 1\n",
                            },
                        )
                    ],
                    mode="native_tool_call",
                )
            if self.step == 2:
                return LLMResponse(
                    tool_calls=[
                        LLMToolCall(
                            id="2",
                            name="workspace_run_pytest",
                            arguments={"project_name": self.project_name},
                        )
                    ],
                    mode="native_tool_call",
                )
            if self.step == 3:
                # Edit file AFTER pytest passed, making tests stale!
                return LLMResponse(
                    tool_calls=[
                        LLMToolCall(
                            id="3",
                            name="workspace_write_file",
                            arguments={
                                "project_name": self.project_name,
                                "path": "broken.py",
                                "content": "def oops(:\n",
                            },
                        )
                    ],
                    mode="native_tool_call",
                )
            return LLMResponse(content="Done after last edit!", mode="text")

        if self.scenario == "missing_startup_verify":
            if self.step == 1:
                return LLMResponse(
                    tool_calls=[
                        LLMToolCall(
                            id="1",
                            name="workspace_write_file",
                            arguments={
                                "project_name": self.project_name,
                                "path": "app.py",
                                "content": "from fastapi import FastAPI\napp = FastAPI()\n@app.get('/health')\ndef h(): return {'ok': True}\n",
                            },
                        )
                    ],
                    mode="native_tool_call",
                )
            if self.step == 2:
                return LLMResponse(
                    tool_calls=[
                        LLMToolCall(
                            id="2",
                            name="workspace_write_file",
                            arguments={
                                "project_name": self.project_name,
                                "path": "test_api.py",
                                "content": "def test_ok():\n    assert True\n",
                            },
                        )
                    ],
                    mode="native_tool_call",
                )
            if self.step == 3:
                return LLMResponse(
                    tool_calls=[
                        LLMToolCall(
                            id="3",
                            name="workspace_run_pytest",
                            arguments={"project_name": self.project_name},
                        )
                    ],
                    mode="native_tool_call",
                )
            # Claims finished WITHOUT running workspace_verify_app!
            return LLMResponse(content="FastAPI app started cleanly!", mode="text")
        return LLMResponse(content="Done.", mode="text")

    async def check_health(self) -> Tuple[bool, str]:
        return True, "ok"


@pytest.mark.asyncio
async def test_strict_completion_blocks_false_success_claims(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    ws_root = tmp_path / "ws"
    # Test strict verification inside explicit test container allowance so pytest executes cleanly
    settings = Settings(
        APPROVED_DIRECTORIES=str(docs),
        WORKSPACE_ROOT=str(ws_root),
        DATABASE_PATH=str(tmp_path / "strict_complete.db"),
        ALLOW_UNISOLATED_AUTONOMOUS_EXECUTION=True,
        ENABLE_BACKGROUND_SCHEDULER=False,
    )
    app = create_app(settings_override=settings)
    async with app.router.lifespan_context(app):
        c = app.state.jarvis

        for idx, (scen, goal) in enumerate(
            [
                ("no_tests", "Build a calculator module with pytest"),
                ("stale_after_edit", "Build helper module with pytest"),
                ("missing_startup_verify", "Build a FastAPI server with /health endpoint"),
            ]
        ):
            pname = f"strict-{idx}"
            await c.workspace_manager.create_project(
                name=pname, autonomy_mode="authorized_workspace", init_git=False
            )
            conv = await c.db.create_conversation(title=scen)
            agent = DevAgent(
                db=c.db,
                workspace=c.workspace_manager,
                tool_registry=c.tool_registry,
                llm=_FalseClaimLLM(scen, pname),
                max_steps=8,
            )
            run = await agent.run(
                project_name=pname,
                goal=goal,
                actor="tester",
                conversation_id=conv.id,
            )
            assert run.status == "failed", f"Expected scenario '{scen}' to fail strict verification, got {run.status}"
