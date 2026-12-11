from __future__ import annotations

import asyncio
import os
import re
import shutil
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from app.core.config import Settings
from app.core.exceptions import SecurityViolationError, ToolExecutionError
from app.core.logging import redact_secrets
from app.workspace.manager import validate_workspace_path

_SHELL_META_RE = re.compile(r"[;&|`$<>!\n\r\x00]")
_PKG_SPEC_RE = re.compile(r"^[A-Za-z0-9._\-\[\]>=<!~,]+$")
_DRIVE_OR_ABS_RE = re.compile(r"^(?:[A-Za-z]:|/|\\\\)")

ALLOWED_GIT_READ_SUBCMDS = {"status", "diff", "log", "branch", "show"}
ALLOWED_GIT_LOCAL_SUBCMDS = {"init", "add", "commit", "checkout", "restore"}
ALLOWED_GIT_EXTERNAL_SUBCMDS = {"push", "pull", "fetch"}
ALLOWED_PYTHON_MODULES = {"pytest", "ruff", "unittest", "pip", "json.tool", "py_compile"}
ALLOWED_NPM_SUBCMDS = {"test", "run", "lint", "build", "--version", "ci", "install"}


def _build_sanitized_env(project_root: Path) -> Dict[str, str]:
    """Construct a minimal environment stripping all API keys, tokens, and secrets."""
    safe_keys = (
        "SYSTEMROOT",
        "WINDIR",
        "TEMP",
        "TMP",
        "PATH",
        "PATHEXT",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
    )
    env = {k: os.environ[k] for k in safe_keys if k in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(project_root.resolve())
    return env


def _validate_arg_safety(arg: str, project_root: Path) -> str:
    if arg is None:
        raise SecurityViolationError("Command argument cannot be None.")
    val = str(arg)
    if _SHELL_META_RE.search(val):
        raise SecurityViolationError(
            f"Blocked unsafe shell metacharacters in argument '{val}'."
        )
    if ".." in Path(val).parts or ".." in val.replace("\\", "/").split("/"):
        raise SecurityViolationError(f"Blocked path traversal '..' in argument '{val}'.")

    # Reject absolute paths pointing outside project_root (allow pure CLI flags like -v or --tb=short)
    check_val = val.split("=", 1)[1] if (val.startswith("--") and "=" in val) else val
    if _DRIVE_OR_ABS_RE.match(check_val):
        validate_workspace_path(check_val, project_root, allow_root=True)
    return val


def _parse_pytest_counts(output: str) -> Dict[str, int]:
    counts: Dict[str, int] = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    for key in ("passed", "failed", "error", "errors", "skipped"):
        matches = re.findall(rf"(\d+)\s+{key}\b", output)
        if matches:
            norm = "errors" if key in ("error", "errors") else key
            counts[norm] = int(matches[-1])
    return counts


async def _terminate_process_tree(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        if os.name == "nt" and proc.pid:
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/F",
                "/T",
                "/PID",
                str(proc.pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(killer.wait(), timeout=5.0)
        else:
            proc.kill()
        await asyncio.wait_for(proc.wait(), timeout=3.0)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class ControlledCommandRunner:
    """
    Controlled, allowlisted subprocess execution engine bound to an authorized workspace.
    Never uses shell=True and never exposes secrets in environment variables.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def resolve_python_executable(self, project_root: Path) -> str:
        local_venv_py = project_root / ".venv" / "Scripts" / "python.exe"
        if local_venv_py.is_file():
            return str(local_venv_py)
        return sys.executable

    async def _run_argv(
        self,
        argv: List[str],
        *,
        project_root: Path,
        timeout_seconds: Optional[int] = None,
        max_output_chars: int = 16000,
    ) -> Dict[str, Any]:
        timeout = timeout_seconds or self.settings.command_execution_timeout_seconds
        env = _build_sanitized_env(project_root)
        started = time.perf_counter()

        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(project_root),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
        except asyncio.TimeoutError:
            timed_out = True
            await _terminate_process_tree(proc)
            stdout_b, stderr_b = b"", f"Process timed out after {timeout}s and was terminated.".encode("utf-8")

        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        stdout = redact_secrets(stdout_b.decode("utf-8", errors="replace"))[:max_output_chars]
        stderr = redact_secrets(stderr_b.decode("utf-8", errors="replace"))[:max_output_chars]
        return {
            "command": [Path(argv[0]).name if idx == 0 else a for idx, a in enumerate(argv)],
            "exit_code": -1 if timed_out else (proc.returncode if proc.returncode is not None else -1),
            "timed_out": timed_out,
            "elapsed_ms": elapsed_ms,
            "stdout": stdout.strip(),
            "stderr": stderr.strip(),
        }

    async def run_python(
        self,
        project_root: Path,
        *,
        script_path: Optional[str] = None,
        module: Optional[str] = None,
        args: Optional[List[str]] = None,
        timeout_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        py = self.resolve_python_executable(project_root)
        safe_args = [_validate_arg_safety(a, project_root) for a in (args or [])]
        for a in safe_args:
            if a in {"-c", "--command"}:
                raise SecurityViolationError(
                    "Inline python '-c' execution is blocked in workspace runner; write a script file instead."
                )

        if module:
            if module not in ALLOWED_PYTHON_MODULES:
                raise SecurityViolationError(
                    f"Python module '{module}' is not in the workspace allowlist."
                )
            argv = [py, "-m", module, *safe_args]
        elif script_path:
            target = validate_workspace_path(script_path, project_root)
            if not target.is_file():
                raise ToolExecutionError(f"Python script '{script_path}' does not exist.")
            argv = [py, str(target), *safe_args]
        else:
            raise ToolExecutionError("Provide either script_path or an allowlisted module.")

        return await self._run_argv(
            argv, project_root=project_root, timeout_seconds=timeout_seconds
        )

    async def run_pytest(
        self,
        project_root: Path,
        *,
        target: str = ".",
        args: Optional[List[str]] = None,
        timeout_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        validated_target = (
            validate_workspace_path(target, project_root, allow_root=True)
            .relative_to(project_root.resolve())
            .as_posix()
        )
        safe_args = [_validate_arg_safety(a, project_root) for a in (args or [])]
        if not any(a in {"-q", "-v", "-vv"} for a in safe_args):
            safe_args.append("-v")
        if validated_target and validated_target != ".":
            safe_args.append(validated_target)

        res = await self.run_python(
            project_root,
            module="pytest",
            args=safe_args,
            timeout_seconds=timeout_seconds,
        )
        combined = f"{res['stdout']}\n{res['stderr']}"
        counts = _parse_pytest_counts(combined)
        res["test_summary"] = {
            **counts,
            "all_passed": res["exit_code"] == 0 and not res["timed_out"],
        }
        return res

    async def run_ruff(
        self,
        project_root: Path,
        *,
        subcommand: str = "check",
        target: str = ".",
        fix: bool = False,
    ) -> Dict[str, Any]:
        if subcommand not in {"check", "format"}:
            raise SecurityViolationError("Only ruff 'check' and 'format' are allowed.")
        validated_target = (
            validate_workspace_path(target, project_root, allow_root=True)
            .relative_to(project_root.resolve())
            .as_posix()
        )
        args = [subcommand]
        if subcommand == "check" and fix:
            args.append("--fix")
        if subcommand == "format" and not fix:
            args.append("--check")
        args.append(validated_target or ".")
        return await self.run_python(project_root, module="ruff", args=args)

    async def run_git(
        self,
        project_root: Path,
        *,
        subcommand: str,
        args: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        sub = (subcommand or "").strip().lower()
        allowed = (
            ALLOWED_GIT_READ_SUBCMDS
            | ALLOWED_GIT_LOCAL_SUBCMDS
            | ALLOWED_GIT_EXTERNAL_SUBCMDS
        )
        if sub not in allowed:
            raise SecurityViolationError(f"Git subcommand '{sub}' is not allowed.")
        git_exe = shutil.which("git")
        if not git_exe:
            raise ToolExecutionError("Git executable was not found on PATH.")
        safe_args = [_validate_arg_safety(a, project_root) for a in (args or [])]
        return await self._run_argv([git_exe, sub, *safe_args], project_root=project_root)

    async def install_packages(
        self,
        project_root: Path,
        *,
        packages: List[str],
        timeout_seconds: int = 90,
    ) -> Dict[str, Any]:
        if not packages:
            raise ToolExecutionError("At least one package name must be provided.")
        cleaned_pkgs: List[str] = []
        for pkg in packages:
            p = (pkg or "").strip()
            if not p or p.startswith("-") or not _PKG_SPEC_RE.match(p):
                raise SecurityViolationError(
                    f"Blocked invalid or unsafe package specifier '{pkg}'."
                )
            cleaned_pkgs.append(p)

        py = self.resolve_python_executable(project_root)
        uv_exe = shutil.which("uv")
        if uv_exe:
            argv = [uv_exe, "pip", "install", "--python", py, *cleaned_pkgs]
        else:
            argv = [py, "-m", "pip", "install", *cleaned_pkgs]
        return await self._run_argv(
            argv, project_root=project_root, timeout_seconds=timeout_seconds
        )

    async def run_node_or_npm(
        self,
        project_root: Path,
        *,
        tool: str,
        args: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if tool not in {"node", "npm"}:
            raise SecurityViolationError("Only 'node' and 'npm' are allowed.")
        exe = shutil.which(tool)
        if not exe:
            raise ToolExecutionError(f"'{tool}' is not installed on this system.")
        safe_args = [_validate_arg_safety(a, project_root) for a in (args or [])]
        if tool == "npm":
            if not safe_args or safe_args[0] not in ALLOWED_NPM_SUBCMDS:
                raise SecurityViolationError(
                    f"npm subcommand must be one of {sorted(ALLOWED_NPM_SUBCMDS)}."
                )
        else:
            for a in safe_args:
                if a in {"-e", "--eval", "-p", "--print"}:
                    raise SecurityViolationError(
                        "Inline node '-e/--eval' execution is blocked; run a workspace JS file."
                    )
        return await self._run_argv([exe, *safe_args], project_root=project_root)

    async def verify_asgi_app_startup(
        self,
        project_root: Path,
        *,
        app_target: str = "app.main:app",
        probe_path: str = "/health",
        startup_timeout_seconds: float = 12.0,
    ) -> Dict[str, Any]:
        """
        Launch a project's ASGI app (e.g. FastAPI uvicorn) on an ephemeral port,
        probe an HTTP endpoint to confirm clean startup, then terminate the process tree.
        """
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$", app_target):
            raise SecurityViolationError(f"Invalid ASGI app target '{app_target}'.")
        if not probe_path.startswith("/"):
            probe_path = "/" + probe_path

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        py = self.resolve_python_executable(project_root)
        env = _build_sanitized_env(project_root)
        argv = [
            py,
            "-m",
            "uvicorn",
            app_target,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(project_root),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        started_ok = False
        status_code: Optional[int] = None
        response_snippet = ""
        probe_url = f"http://127.0.0.1:{port}{probe_path}"
        deadline = time.monotonic() + startup_timeout_seconds

        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                while time.monotonic() < deadline:
                    if proc.returncode is not None:
                        break
                    for path_try in (probe_path, "/docs", "/"):
                        try:
                            resp = await client.get(f"http://127.0.0.1:{port}{path_try}")
                            if resp.status_code < 500:
                                started_ok = True
                                status_code = resp.status_code
                                probe_url = f"http://127.0.0.1:{port}{path_try}"
                                response_snippet = resp.text[:300]
                                break
                        except Exception:
                            continue
                    if started_ok:
                        break
                    await asyncio.sleep(0.35)
        finally:
            await _terminate_process_tree(proc)

        stdout_text = ""
        stderr_text = ""
        try:
            if proc.stdout:
                stdout_text = (await asyncio.wait_for(proc.stdout.read(), timeout=1.0)).decode(
                    "utf-8", errors="replace"
                )[:3000]
            if proc.stderr:
                stderr_text = (await asyncio.wait_for(proc.stderr.read(), timeout=1.0)).decode(
                    "utf-8", errors="replace"
                )[:3000]
        except Exception:
            pass

        return {
            "started_ok": started_ok,
            "app_target": app_target,
            "probe_url": probe_url,
            "http_status": status_code,
            "response_snippet": response_snippet,
            "stdout": redact_secrets(stdout_text).strip(),
            "stderr": redact_secrets(stderr_text).strip(),
        }
