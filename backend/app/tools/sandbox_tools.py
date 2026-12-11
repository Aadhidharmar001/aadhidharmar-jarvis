from __future__ import annotations

import ast
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Set

from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.exceptions import SecurityViolationError, ToolExecutionError
from app.models.schemas import PermissionLevel
from app.tools.registry import RegisteredTool, ToolRegistry

BLOCKED_MODULES: Set[str] = {
    "subprocess",
    "ctypes",
    "winreg",
    "socket",
    "multiprocessing",
    "pty",
    "fcntl",
    "resource",
    "signal",
    "webbrowser",
    "shutil",
    "importlib",
    "runpy",
    "pickle",
    "marshal",
    "os",
    "sys",
    "http",
    "urllib",
    "httpx",
    "requests",
    "playwright",
    "pyautogui",
    "pip",
    "ensurepip",
    "venv",
    "distutils",
    "setuptools",
    "pkg_resources",
}

BLOCKED_CALLS: Set[str] = {
    "__import__",
    "eval",
    "exec",
    "compile",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
}


class RunPythonInput(BaseModel):
    code: str = Field(
        ...,
        min_length=1,
        max_length=20000,
        description="Python code to execute in an isolated sandbox (no network or host OS access).",
    )
    purpose: str = Field(
        default="",
        max_length=300,
        description="Short explanation of what the script computes.",
    )


def validate_python_ast(code: str) -> None:
    """Staticaly reject dangerous imports and dynamic execution primitives."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ToolExecutionError(f"Python syntax error on line {exc.lineno}: {exc.msg}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in BLOCKED_MODULES:
                    raise SecurityViolationError(
                        f"Blocked import '{alias.name}' in Python sandbox."
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in BLOCKED_MODULES:
                    raise SecurityViolationError(
                        f"Blocked import from '{node.module}' in Python sandbox."
                    )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
                raise SecurityViolationError(
                    f"Blocked call '{node.func.id}()' in Python sandbox."
                )
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                if node.attr not in {"__name__", "__doc__"}:
                    raise SecurityViolationError(
                        f"Blocked dunder attribute '{node.attr}' in Python sandbox."
                    )


_SANDBOX_HARNESS = r"""
import json
import os
import sys
from pathlib import Path

sandbox_dir = Path(os.environ["JARVIS_SANDBOX_DIR"]).resolve()
code = sys.stdin.read()

def _is_within_sandbox(target_path: str) -> bool:
    try:
        p = Path(target_path)
        if not p.is_absolute():
            p = (sandbox_dir / p).resolve()
        else:
            p = p.resolve()
        return p == sandbox_dir or p.is_relative_to(sandbox_dir)
    except Exception:
        return False

def _audit_hook(event, args):
    if event in ("subprocess.Popen", "os.system", "os.spawn", "os.exec", "winreg.OpenKey", "ctypes.dlopen"):
        raise PermissionError(f"Blocked runtime event: {event}")
    if event.startswith("socket."):
        raise PermissionError(f"Network access is disabled in Python sandbox ({event})")
    if event == "open" and args:
        path_arg = args[0]
        if isinstance(path_arg, (str, bytes, os.PathLike)):
            path_str = os.fsdecode(path_arg)
            mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
            # Allow Python stdlib reads outside sandbox only in read-only mode from sys.prefix
            if _is_within_sandbox(path_str):
                return
            if "w" not in mode and "a" not in mode and "+" not in mode and "x" not in mode:
                try:
                    resolved = Path(path_str).resolve()
                    stdlib_roots = [Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()]
                    if any(resolved == r or resolved.is_relative_to(r) for r in stdlib_roots):
                        return
                except Exception:
                    pass
            raise PermissionError(f"File access outside sandbox denied: {path_str}")

sys.addaudithook(_audit_hook)
os.chdir(sandbox_dir)
namespace = {"__name__": "__main__"}
exec(compile(code, "<jarvis_sandbox>", "exec"), namespace)
"""


async def execute_sandboxed_python(
    code: str,
    sandbox_dir: Path,
    timeout_seconds: int = 15,
) -> str:
    """Validate and run Python code inside a hardened isolated subprocess."""
    validate_python_ast(code)
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    resolved_sandbox = sandbox_dir.resolve()

    clean_env = {
        "JARVIS_SANDBOX_DIR": str(resolved_sandbox),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
    }

    started = time.perf_counter()
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        _SANDBOX_HARNESS,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(resolved_sandbox),
        env=clean_env,
    )

    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(input=code.encode("utf-8")),
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        try:
            proc.kill()
            await proc.wait()
        except Exception:
            pass
        raise ToolExecutionError(
            f"Sandboxed Python execution timed out after {timeout_seconds}s."
        ) from exc

    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    stdout = stdout_b.decode("utf-8", errors="replace").strip()
    stderr = stderr_b.decode("utf-8", errors="replace").strip()

    result = {
        "exit_code": proc.returncode,
        "elapsed_ms": elapsed_ms,
        "sandbox_dir": str(resolved_sandbox),
        "stdout": stdout[:4000] if stdout else "",
        "stderr": stderr[:2000] if stderr else "",
    }
    return json.dumps(result, indent=2)


def register_sandbox_tools(
    registry: ToolRegistry,
    settings: Settings,
) -> None:
    """Register Milestone 2 sandboxed Python execution tool."""
    if not settings.enable_python_sandbox:
        return

    timeout = settings.python_sandbox_timeout_seconds

    async def handle_run_python(args: RunPythonInput) -> str:
        approved = settings.resolved_approved_directories()
        if not approved:
            raise SecurityViolationError("No approved directories are configured for sandbox.")
        sandbox_dir = approved[0] / "_sandbox"
        return await execute_sandboxed_python(
            code=args.code,
            sandbox_dir=sandbox_dir,
            timeout_seconds=timeout,
        )

    registry.register(
        RegisteredTool(
            name="run_approved_python",
            description=(
                "Execute Python code in an isolated sandbox (math, data analysis, JSON/CSV, "
                "files in _sandbox; no network or host OS access). Requires human approval."
            ),
            input_model=RunPythonInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout + 2,
            handler=handle_run_python,
        )
    )
