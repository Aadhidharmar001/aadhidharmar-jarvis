from __future__ import annotations

import asyncio
import json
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
from app.execution.isolation import (
    ExecutionIsolationManager,
    HostIsolationCapability,
    WindowsJobObject,
)
from app.workspace.manager import _is_reparse_or_symlink, validate_workspace_path

_SHELL_META_RE = re.compile(r"[;&|`$<>!\n\r\x00]")
_PKG_SPEC_RE = re.compile(r"^[A-Za-z0-9._\-\[\]>=<!~,]+$")
_NPM_PKG_SPEC_RE = re.compile(r"^(?:@[A-Za-z0-9._-]+/)?[A-Za-z0-9._-]+(?:@[A-Za-z0-9._^~>=<|-]+)?$")
_DRIVE_OR_ABS_RE = re.compile(r"^(?:[A-Za-z]:|/|\\\\)")
_EMBEDDED_ABS_RE = re.compile(r"(?:[A-Za-z]:[\\/]|file://|~(?:/|\\|$)|%[A-Za-z0-9_]+%)", re.IGNORECASE)
_UNSAFE_NPM_SCRIPT_RE = re.compile(r"(?:[;&|`$<>!]|\b(?:powershell|pwsh|cmd(?:\.exe)?|curl|wget|bash|sh)\b|\.\.[\\/])", re.IGNORECASE)

ALLOWED_GIT_READ_SUBCMDS = {"status", "diff", "log", "branch", "show"}
ALLOWED_GIT_LOCAL_SUBCMDS = {"init", "add", "commit", "checkout", "restore"}
ALLOWED_GIT_EXTERNAL_SUBCMDS = {"push", "pull", "fetch"}

# `pip` is intentionally EXCLUDED so dependency installs MUST use the approval-gated tool.
ALLOWED_PYTHON_MODULES = {"pytest", "ruff", "unittest", "json.tool", "py_compile"}
_BLOCKED_PY_MODULES = {"pip", "ensurepip", "venv", "virtualenv", "easy_install", "distutils", "setuptools", "uv"}

ALLOWED_NPM_SUBCMDS = {"--version", "test", "run", "lint", "build"}
_BLOCKED_NPM_SUBCMDS = {"install", "ci", "i", "add", "update", "up", "exec", "x", "npx", "pkg", "config", "set", "publish", "login", "token"}
_BLOCKED_NODE_FLAGS = {"-e", "--eval", "-p", "--print", "-r", "--require", "--import", "--loader", "--experimental-loader", "-i", "--interactive"}
_BLOCKED_GIT_FLAGS = {
    "-c",
    "--config",
    "--config-env",
    "--exec-path",
    "--git-dir",
    "--work-tree",
    "--upload-pack",
    "--receive-pack",
    "--ext-diff",
    "--textconv",
    "--template",
    "-u",
}
_BLOCKED_PYTEST_FLAGS = {"-p", "--override-ini", "--rootdir", "--confcutdir", "--basetemp", "-c"}


def _filtered_system_path(project_root: Path, workspace_root: Path) -> str:
    proj = project_root.resolve()
    ws = workspace_root.resolve()
    raw = os.environ.get("PATH", "")
    kept: List[str] = []
    for entry in raw.split(os.pathsep):
        cleaned = entry.strip().strip('"')
        if not cleaned or cleaned in {".", ".."}:
            continue
        p = Path(cleaned)
        if not p.is_absolute():
            continue
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp == proj or rp.is_relative_to(proj) or rp == ws or rp.is_relative_to(ws):
            continue
        kept.append(str(rp))
    return os.pathsep.join(kept)


def _resolve_trusted_executable(tool_name: str, project_root: Path, workspace_root: Path) -> str:
    safe_path = _filtered_system_path(project_root, workspace_root)
    exe = shutil.which(tool_name, path=safe_path)
    if not exe:
        raise ToolExecutionError(f"Trusted executable '{tool_name}' was not found on system PATH.")
    resolved = Path(exe).resolve()
    proj = project_root.resolve()
    ws = workspace_root.resolve()
    if resolved.is_relative_to(proj) or resolved.is_relative_to(ws):
        raise SecurityViolationError(
            f"Blocked untrusted executable '{resolved}' located inside workspace."
        )
    return str(resolved)


def _build_sanitized_env(
    project_root: Path,
    workspace_root: Path,
    *,
    allow_network: bool = False,
    virtual_env: Optional[Path] = None,
) -> Dict[str, str]:
    """
    Construct a minimal environment stripping all API keys, secrets, user home paths,
    and host credentials, isolating HOME/TEMP/TMP/GIT_CONFIG inside `.jarvis/runtime`.
    """
    proj = project_root.resolve()
    runtime_dir = proj / ".jarvis" / "runtime"
    tmp_dir = runtime_dir / "tmp"
    home_dir = runtime_dir / "home"
    appdata_dir = runtime_dir / "appdata"
    for d in (runtime_dir, tmp_dir, home_dir, appdata_dir):
        d.mkdir(parents=True, exist_ok=True)
    empty_gitconfig = runtime_dir / "empty_gitconfig"
    if not empty_gitconfig.exists():
        empty_gitconfig.write_text("", encoding="utf-8")

    safe_keys = (
        "SYSTEMROOT",
        "WINDIR",
        "PATHEXT",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
    )
    env = {k: os.environ[k] for k in safe_keys if k in os.environ}
    env["PATH"] = _filtered_system_path(proj, workspace_root)
    env["NoDefaultCurrentDirectoryInExePath"] = "1"

    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    env["TMPDIR"] = str(tmp_dir)
    env["HOME"] = str(home_dir)
    env["USERPROFILE"] = str(home_dir)
    env["APPDATA"] = str(appdata_dir)
    env["LOCALAPPDATA"] = str(appdata_dir)

    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = str(proj)
    env["PIP_REQUIRE_VIRTUALENV"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    if virtual_env is not None:
        env["VIRTUAL_ENV"] = str(virtual_env.resolve())

    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_ATTR_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = str(empty_gitconfig)
    env["GIT_TERMINAL_PROMPT"] = "0"

    env["npm_config_cache"] = str(runtime_dir / "npm_cache")
    env["npm_config_userconfig"] = str(empty_gitconfig)

    if not allow_network:
        env["JARVIS_NO_NETWORK"] = "1"
        env["HTTP_PROXY"] = "http://127.0.0.1:0"
        env["HTTPS_PROXY"] = "http://127.0.0.1:0"
        env["ALL_PROXY"] = "http://127.0.0.1:0"
        env["NO_PROXY"] = ""
    return env


def _validate_arg_safety(arg: str, project_root: Path, *, allow_file_url: bool = False) -> str:
    if arg is None:
        raise SecurityViolationError("Command argument cannot be None.")
    val = str(arg)
    if _SHELL_META_RE.search(val):
        raise SecurityViolationError(
            f"Blocked unsafe shell metacharacters in argument '{val}'."
        )
    if ".." in Path(val).parts or ".." in val.replace("\\", "/").split("/"):
        raise SecurityViolationError(f"Blocked path traversal '..' in argument '{val}'.")
    if not allow_file_url and "file://" in val.lower():
        raise SecurityViolationError(f"Blocked file:// URI in argument '{val}'.")
    if "~" in val and (val.startswith("~") or "/~" in val or "\\~" in val):
        raise SecurityViolationError(f"Blocked home-directory expansion '~' in argument '{val}'.")
    if re.search(r"%[A-Za-z0-9_]+%", val):
        raise SecurityViolationError(f"Blocked Windows env-var reference in argument '{val}'.")

    # Inspect `--flag=value` and `-xvalue` embedded paths
    check_val = val.split("=", 1)[1] if (val.startswith("--") and "=" in val) else val
    if _DRIVE_OR_ABS_RE.match(check_val):
        validate_workspace_path(check_val, project_root, allow_root=True)
    else:
        match = _EMBEDDED_ABS_RE.search(check_val)
        if match:
            candidate = check_val[match.start():]
            if _DRIVE_OR_ABS_RE.match(candidate):
                validate_workspace_path(candidate, project_root, allow_root=True)
            else:
                raise SecurityViolationError(
                    f"Blocked unsafe path pattern in argument '{val}'."
                )
    return val


def _parse_pytest_counts(output: str) -> Dict[str, int]:
    counts: Dict[str, int] = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    for key in ("passed", "failed", "error", "errors", "skipped"):
        matches = re.findall(rf"(\d+)\s+{key}\b", output)
        if matches:
            norm = "errors" if key in ("error", "errors") else key
            counts[norm] = int(matches[-1])
    return counts


async def _terminate_process_tree(
    proc: asyncio.subprocess.Process,
    job: Optional[WindowsJobObject] = None,
) -> None:
    if job is not None:
        job.terminate(1)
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
    Enforces Win32 Job Object limits on Windows (or Docker isolation when configured),
    blocks shell=True, eliminates global interpreter package mutations, disables Git hooks,
    blocks npm lifecycle scripts, and strips host secrets from the environment.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.isolation = ExecutionIsolationManager(settings)
        self._active_processes: Dict[str, asyncio.subprocess.Process] = {}
        self._active_jobs: Dict[str, WindowsJobObject] = {}

    def isolation_status(self, *, refresh: bool = False) -> HostIsolationCapability:
        return self.isolation.probe_capability(refresh=refresh)

    async def cancel_run_processes(self, run_id: str) -> None:
        proc = self._active_processes.pop(run_id, None)
        job = self._active_jobs.pop(run_id, None)
        if proc is not None:
            await _terminate_process_tree(proc, job)
        elif job is not None:
            job.terminate(1)
        if job is not None:
            job.close()

    def _project_venv_python_path(self, project_root: Path) -> Path:
        proj = project_root.resolve()
        venv_dir = proj / ".venv"
        if _is_reparse_or_symlink(venv_dir):
            raise SecurityViolationError("Project .venv cannot be a symlink or junction.")
        rel = (
            Path(".venv") / "Scripts" / "python.exe"
            if os.name == "nt"
            else Path(".venv") / "bin" / "python"
        )
        candidate = (proj / rel).resolve()
        venv_resolved = venv_dir.resolve()
        if not candidate.is_relative_to(venv_resolved):
            raise SecurityViolationError("Resolved venv python escapes project .venv.")
        return candidate

    def resolve_python_executable(self, project_root: Path) -> tuple[str, bool]:
        """Return (executable_path, is_project_venv). Read-only host tools fall back carefully."""
        venv_py = self._project_venv_python_path(project_root)
        if venv_py.is_file():
            return str(venv_py), True
        return sys.executable, False

    async def ensure_project_venv(self, project_root: Path, run_id: Optional[str] = None) -> Path:
        """Create a dedicated project `.venv` and guarantee package installs NEVER touch global Python."""
        proj = project_root.resolve()
        venv_dir = proj / ".venv"
        venv_py = self._project_venv_python_path(proj)
        if not venv_py.is_file():
            try:
                uv_exe = _resolve_trusted_executable(
                    "uv", proj, self.settings.resolved_workspace_root()
                )
                argv = [uv_exe, "venv", str(venv_dir), "--python", sys.executable]
            except ToolExecutionError:
                argv = [sys.executable, "-m", "venv", str(venv_dir)]
            res = await self._run_argv(
                argv,
                project_root=proj,
                timeout_seconds=60,
                allow_network=False,
                run_id=run_id,
            )
            if res["exit_code"] != 0 or not venv_py.is_file():
                raise ToolExecutionError(
                    f"Failed to create dedicated project virtualenv in '{venv_dir}': {res['stderr'] or res['stdout']}"
                )

        resolved_py = venv_py.resolve()
        if resolved_py == Path(sys.executable).resolve() or not resolved_py.is_relative_to(venv_dir.resolve()):
            raise SecurityViolationError(
                "Refusing package operation: interpreter is not isolated inside project .venv."
            )
        return resolved_py

    async def _run_argv(
        self,
        argv: List[str],
        *,
        project_root: Path,
        timeout_seconds: Optional[int] = None,
        max_output_chars: int = 16000,
        allow_network: bool = False,
        virtual_env: Optional[Path] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        proj = project_root.resolve()
        ws_root = self.settings.resolved_workspace_root()
        timeout = timeout_seconds or self.settings.command_execution_timeout_seconds

        cap = self.isolation.probe_capability()
        actual_argv = list(argv)
        if cap.backend == "docker":
            docker_exe = _resolve_trusted_executable("docker", proj, ws_root)
            # Container commands use Linux binary names (`python`, `pytest`, `git`, etc.)
            inner = [Path(argv[0]).name if idx == 0 else a for idx, a in enumerate(argv)]
            if inner and inner[0].lower().endswith(".exe"):
                inner[0] = inner[0][:-4]
            actual_argv = self.isolation.build_docker_run_argv(
                docker_exe=docker_exe,
                project_root=proj,
                inner_argv=inner,
                network_enabled=allow_network,
            )

        env = _build_sanitized_env(
            proj,
            ws_root,
            allow_network=allow_network,
            virtual_env=virtual_env,
        )
        started = time.perf_counter()
        job = WindowsJobObject(self.isolation.limits)

        proc = await asyncio.create_subprocess_exec(
            *actual_argv,
            cwd=str(proj),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        if proc.pid and job.active:
            job.assign_pid(proc.pid)
        if run_id:
            self._active_processes[run_id] = proc
            self._active_jobs[run_id] = job

        timed_out = False
        cancelled = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
        except asyncio.TimeoutError:
            timed_out = True
            await _terminate_process_tree(proc, job)
            stdout_b, stderr_b = b"", f"Process timed out after {timeout}s and was terminated.".encode("utf-8")
        except asyncio.CancelledError:
            cancelled = True
            await _terminate_process_tree(proc, job)
            raise
        finally:
            if run_id:
                self._active_processes.pop(run_id, None)
                self._active_jobs.pop(run_id, None)
            if not cancelled:
                job.close()

        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        stdout = redact_secrets(stdout_b.decode("utf-8", errors="replace"))[:max_output_chars]
        stderr = redact_secrets(stderr_b.decode("utf-8", errors="replace"))[:max_output_chars]
        return {
            "command": [Path(argv[0]).name if idx == 0 else a for idx, a in enumerate(argv)],
            "exit_code": -1 if timed_out else (proc.returncode if proc.returncode is not None else -1),
            "timed_out": timed_out,
            "elapsed_ms": elapsed_ms,
            "isolation_backend": cap.backend,
            "process_limits_enforced": job.active or cap.backend == "docker",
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
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        py, is_venv = self.resolve_python_executable(project_root)
        safe_args = [_validate_arg_safety(a, project_root) for a in (args or [])]
        for a in safe_args:
            low = a.strip().lower()
            if low in {"-c", "--command", "-m"} or low.startswith("-c"):
                raise SecurityViolationError(
                    "Inline python '-c' and arbitrary '-m' flags are blocked in workspace runner."
                )
            if any(b == low or low.startswith(f"{b}.") for b in _BLOCKED_PY_MODULES):
                raise SecurityViolationError(
                    f"Package manager / blocked module argument '{a}' is prohibited here; use workspace_install_packages."
                )

        base_flags = [] if is_venv else ["-s"]

        if module:
            mod_norm = module.strip()
            mod_root = mod_norm.split(".")[0].lower()
            if mod_root in _BLOCKED_PY_MODULES or mod_norm not in ALLOWED_PYTHON_MODULES:
                raise SecurityViolationError(
                    f"Python module '{module}' is not allowed in workspace execution; package installation requires the dedicated approval-gated tool."
                )
            if mod_norm == "pytest":
                for a in safe_args:
                    flag_name = a.split("=", 1)[0]
                    if flag_name in _BLOCKED_PYTEST_FLAGS or a.startswith("-p"):
                        raise SecurityViolationError(
                            f"Blocked unsafe pytest flag '{a}'."
                        )
            argv = [py, *base_flags, "-m", mod_norm, *safe_args]
        elif script_path:
            target = validate_workspace_path(script_path, project_root)
            if not target.is_file():
                raise ToolExecutionError(f"Python script '{script_path}' does not exist.")
            argv = [py, *base_flags, str(target), *safe_args]
        else:
            raise ToolExecutionError("Provide either script_path or an allowlisted module.")

        return await self._run_argv(
            argv,
            project_root=project_root,
            timeout_seconds=timeout_seconds,
            allow_network=False,
            run_id=run_id,
        )

    async def run_pytest(
        self,
        project_root: Path,
        *,
        target: str = ".",
        args: Optional[List[str]] = None,
        timeout_seconds: Optional[int] = None,
        run_id: Optional[str] = None,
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
            run_id=run_id,
        )
        combined = f"{res['stdout']}\n{res['stderr']}"
        counts = _parse_pytest_counts(combined)
        res["test_summary"] = {
            **counts,
            "all_passed": (
                res["exit_code"] == 0
                and not res["timed_out"]
                and counts["failed"] == 0
                and counts["errors"] == 0
                and counts["passed"] > 0
            ),
        }
        return res

    async def run_ruff(
        self,
        project_root: Path,
        *,
        subcommand: str = "check",
        target: str = ".",
        fix: bool = False,
        run_id: Optional[str] = None,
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
        return await self.run_python(project_root, module="ruff", args=args, run_id=run_id)

    async def run_git(
        self,
        project_root: Path,
        *,
        subcommand: str,
        args: Optional[List[str]] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        sub = (subcommand or "").strip().lower()
        allowed = (
            ALLOWED_GIT_READ_SUBCMDS
            | ALLOWED_GIT_LOCAL_SUBCMDS
            | ALLOWED_GIT_EXTERNAL_SUBCMDS
        )
        if sub not in allowed:
            raise SecurityViolationError(f"Git subcommand '{sub}' is not allowed.")

        git_exe = _resolve_trusted_executable(
            "git", project_root, self.settings.resolved_workspace_root()
        )
        safe_args = [_validate_arg_safety(a, project_root) for a in (args or [])]
        for a in safe_args:
            flag_name = a.split("=", 1)[0].strip().lower()
            if flag_name in _BLOCKED_GIT_FLAGS or flag_name.startswith("-c"):
                raise SecurityViolationError(
                    f"Blocked potentially dangerous git flag '{a}'."
                )

        # Force-disable `.git/hooks/*` and local `.git/config` code execution vectors
        empty_hooks = project_root.resolve() / ".jarvis" / "empty_hooks"
        empty_hooks.mkdir(parents=True, exist_ok=True)
        safe_git_cfg = [
            "-c",
            f"core.hooksPath={empty_hooks}",
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.sshCommand=false",
            "-c",
            "protocol.ext.allow=never",
            "-c",
            "diff.external=",
        ]
        allow_network = sub in ALLOWED_GIT_EXTERNAL_SUBCMDS
        return await self._run_argv(
            [git_exe, *safe_git_cfg, sub, *safe_args],
            project_root=project_root,
            allow_network=allow_network,
            run_id=run_id,
        )

    async def install_packages(
        self,
        project_root: Path,
        *,
        packages: List[str],
        timeout_seconds: int = 90,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not packages:
            raise ToolExecutionError("At least one package name must be provided.")
        cleaned_pkgs: List[str] = []
        for pkg in packages:
            p = (pkg or "").strip()
            if (
                not p
                or p.startswith("-")
                or "://" in p
                or p.lower().startswith("file:")
                or ".." in p
                or not _PKG_SPEC_RE.match(p)
            ):
                raise SecurityViolationError(
                    f"Blocked invalid or unsafe package specifier '{pkg}'."
                )
            cleaned_pkgs.append(p)

        # Strictly create/use dedicated project `.venv`, NEVER global Python!
        venv_py = await self.ensure_project_venv(project_root, run_id=run_id)
        venv_dir = (project_root.resolve() / ".venv").resolve()

        try:
            uv_exe = _resolve_trusted_executable(
                "uv", project_root, self.settings.resolved_workspace_root()
            )
            argv = [uv_exe, "pip", "install", "--python", str(venv_py), *cleaned_pkgs]
        except ToolExecutionError:
            argv = [str(venv_py), "-m", "pip", "install", "--no-input", *cleaned_pkgs]

        return await self._run_argv(
            argv,
            project_root=project_root,
            timeout_seconds=timeout_seconds,
            allow_network=True,
            virtual_env=venv_dir,
            run_id=run_id,
        )

    def _inspect_npm_package_json_scripts(self, project_root: Path, subcmd: str, args: List[str]) -> None:
        if subcmd == "--version":
            return
        pkg_file = project_root.resolve() / "package.json"
        if not pkg_file.is_file():
            raise ToolExecutionError("package.json not found in workspace for npm script verification.")
        try:
            pkg_data = json.loads(pkg_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ToolExecutionError(f"Invalid package.json: {exc}") from exc
        scripts = pkg_data.get("scripts") or {}
        if not isinstance(scripts, dict):
            return

        script_name = subcmd
        if subcmd == "run" and len(args) >= 2:
            script_name = args[1]

        for candidate_key in (f"pre{script_name}", script_name, f"post{script_name}"):
            cmd_val = scripts.get(candidate_key)
            if isinstance(cmd_val, str) and _UNSAFE_NPM_SCRIPT_RE.search(cmd_val):
                raise SecurityViolationError(
                    f"Blocked unsafe shell pattern in package.json script '{candidate_key}': '{cmd_val}'."
                )

    async def run_node_or_npm(
        self,
        project_root: Path,
        *,
        tool: str,
        args: Optional[List[str]] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if tool not in {"node", "npm"}:
            raise SecurityViolationError("Only 'node' and 'npm' are allowed.")
        exe = _resolve_trusted_executable(
            tool, project_root, self.settings.resolved_workspace_root()
        )
        safe_args = [_validate_arg_safety(a, project_root) for a in (args or [])]
        if tool == "npm":
            if not safe_args:
                raise SecurityViolationError("npm requires a subcommand.")
            if any(a.strip().lower() in _BLOCKED_NPM_SUBCMDS for a in safe_args):
                raise SecurityViolationError(
                    "npm package installation/mutation commands must use the approval-gated workspace_npm_install tool."
                )
            subcmd = safe_args[0]
            if subcmd not in ALLOWED_NPM_SUBCMDS:
                raise SecurityViolationError(
                    f"npm subcommand '{subcmd}' must be one of {sorted(ALLOWED_NPM_SUBCMDS)}."
                )
            self._inspect_npm_package_json_scripts(project_root, subcmd, safe_args)
            if subcmd != "--version" and "--ignore-scripts" not in safe_args:
                # Always disable arbitrary pre/post lifecycle hooks on npm scripts
                safe_args = [subcmd, "--ignore-scripts", *safe_args[1:]]
        else:
            for a in safe_args:
                flag_name = a.split("=", 1)[0].strip().lower()
                if flag_name in _BLOCKED_NODE_FLAGS:
                    raise SecurityViolationError(
                        f"Blocked unsafe Node flag '{a}'; execute an approved workspace JS file instead."
                    )
        return await self._run_argv(
            [exe, *safe_args],
            project_root=project_root,
            allow_network=False,
            run_id=run_id,
        )

    async def install_npm_packages(
        self,
        project_root: Path,
        *,
        packages: List[str],
        timeout_seconds: int = 90,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        exe = _resolve_trusted_executable(
            "npm", project_root, self.settings.resolved_workspace_root()
        )
        cleaned: List[str] = []
        for pkg in packages:
            p = (pkg or "").strip()
            if (
                not p
                or p.startswith("-")
                or "://" in p
                or p.lower().startswith("file:")
                or ".." in p
                or not _NPM_PKG_SPEC_RE.match(p)
            ):
                raise SecurityViolationError(
                    f"Blocked invalid or unsafe npm package specifier '{pkg}'."
                )
            cleaned.append(p)
        argv = [exe, "install", "--ignore-scripts", "--no-audit", "--no-fund", *cleaned]
        return await self._run_argv(
            argv,
            project_root=project_root,
            timeout_seconds=timeout_seconds,
            allow_network=True,
            run_id=run_id,
        )

    async def verify_asgi_app_startup(
        self,
        project_root: Path,
        *,
        app_target: str = "app.main:app",
        probe_path: str = "/health",
        startup_timeout_seconds: float = 12.0,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Launch a project's ASGI app on a localhost ephemeral port,
        probe an HTTP endpoint to confirm clean startup, then terminate the Job/process tree.
        """
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$", app_target):
            raise SecurityViolationError(f"Invalid ASGI app target '{app_target}'.")
        if not probe_path.startswith("/"):
            probe_path = "/" + probe_path

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        proj = project_root.resolve()
        ws_root = self.settings.resolved_workspace_root()
        py, is_venv = self.resolve_python_executable(proj)
        base_flags = [] if is_venv else ["-s"]
        env = _build_sanitized_env(proj, ws_root, allow_network=False)
        argv = [
            py,
            *base_flags,
            "-m",
            "uvicorn",
            app_target,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        job = WindowsJobObject(self.isolation.limits)
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(proj),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        if proc.pid and job.active:
            job.assign_pid(proc.pid)
        if run_id:
            self._active_processes[run_id] = proc
            self._active_jobs[run_id] = job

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
            if run_id:
                self._active_processes.pop(run_id, None)
                self._active_jobs.pop(run_id, None)
            await _terminate_process_tree(proc, job)
            job.close()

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
