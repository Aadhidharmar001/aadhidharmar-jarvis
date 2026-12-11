from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import Settings
from app.core.exceptions import SecurityViolationError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExecutionLimits:
    memory_limit_mb: int = 512
    cpu_percent: int = 75
    max_processes: int = 32
    timeout_seconds: int = 45


@dataclass(frozen=True)
class HostIsolationCapability:
    backend: str
    isolated: bool
    autonomous_execution_allowed: bool
    process_limits_enforced: bool
    filesystem_isolated: bool
    network_isolated: bool
    limitation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class WindowsJobObject:
    """
    OS-level Windows Job Object enforcing:
      - Guaranteed process-tree termination on close or timeout (KILL_ON_JOB_CLOSE)
      - Hard active-process count cap (ActiveProcessLimit)
      - Hard per-process and job memory limits (ProcessMemoryLimit / JobMemoryLimit)
      - Optional CPU rate hard cap when supported by the host kernel

    Note: A Windows Job Object limits resources and process lifetimes cleanly, but does NOT
    isolate host user filesystem permissions or sockets across unrelated host processes.
    """

    def __init__(self, limits: ExecutionLimits) -> None:
        self.limits = limits
        self._handle: Optional[int] = None
        self._k32 = None
        if os.name != "nt":
            return

        from ctypes import wintypes

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        class _JOBOBJECT_CPU_RATE_CONTROL_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("ControlFlags", wintypes.DWORD),
                ("CpuRate", wintypes.DWORD),
            ]

        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            job = k32.CreateJobObjectW(None, None)
            if not job:
                return

            mem_bytes = max(64, int(limits.memory_limit_mb)) * 1024 * 1024
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            # KILL_ON_JOB_CLOSE (0x2000) | ACTIVE_PROCESS (0x0008) | PROCESS_MEMORY (0x0100) | JOB_MEMORY (0x0200)
            info.BasicLimitInformation.LimitFlags = 0x2000 | 0x0008 | 0x0100 | 0x0200
            info.BasicLimitInformation.ActiveProcessLimit = max(2, int(limits.max_processes))
            info.ProcessMemoryLimit = mem_bytes
            info.JobMemoryLimit = mem_bytes

            ok = k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
            if not ok:
                k32.CloseHandle(job)
                return

            # Best-effort CPU rate hard cap (class 15: ENABLE=0x1 | HARD_CAP=0x4; CpuRate = pct * 100)
            cpu_info = _JOBOBJECT_CPU_RATE_CONTROL_INFORMATION()
            cpu_pct = max(10, min(100, int(limits.cpu_percent)))
            cpu_info.ControlFlags = 0x1 | 0x4
            cpu_info.CpuRate = cpu_pct * 100
            k32.SetInformationJobObject(
                job, 15, ctypes.byref(cpu_info), ctypes.sizeof(cpu_info)
            )

            self._k32 = k32
            self._handle = int(job)
        except Exception as exc:
            logger.debug("Failed to initialize Windows Job Object: %s", exc)
            self._handle = None

    @property
    def active(self) -> bool:
        return self._handle is not None

    def assign_pid(self, pid: int) -> bool:
        if not self._handle or not self._k32 or not pid:
            return False
        # PROCESS_SET_QUOTA (0x0100) | PROCESS_TERMINATE (0x0001) | SYNCHRONIZE (0x00100000)
        hproc = self._k32.OpenProcess(0x0100 | 0x0001 | 0x00100000, False, int(pid))
        if not hproc:
            return False
        try:
            ok = self._k32.AssignProcessToJobObject(self._handle, hproc)
            return bool(ok)
        finally:
            self._k32.CloseHandle(hproc)

    def terminate(self, exit_code: int = 1) -> None:
        if self._handle and self._k32:
            try:
                self._k32.TerminateJobObject(self._handle, int(exit_code))
            except Exception:
                pass

    def close(self) -> None:
        if self._handle and self._k32:
            try:
                self._k32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


class ExecutionIsolationManager:
    """
    Evaluates and builds strong execution isolation boundaries.

    On Windows without Docker/VM isolation, genuine filesystem & outbound network
    isolation cannot be guaranteed across arbitrary user code, so autonomous
    execution of untrusted project code MUST remain disabled until a verified
    container backend is configured.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._docker_checked_ok: Optional[bool] = None

    @property
    def limits(self) -> ExecutionLimits:
        return ExecutionLimits(
            memory_limit_mb=self.settings.sandbox_memory_limit_mb,
            cpu_percent=self.settings.sandbox_cpu_percent,
            max_processes=self.settings.sandbox_max_processes,
            timeout_seconds=self.settings.command_execution_timeout_seconds,
        )

    def check_docker_available(self, *, refresh: bool = False) -> bool:
        if self._docker_checked_ok is not None and not refresh:
            return self._docker_checked_ok
        docker_exe = shutil.which("docker")
        if not docker_exe:
            self._docker_checked_ok = False
            return False
        try:
            res = subprocess.run(
                [docker_exe, "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                timeout=4,
                shell=False,
            )
            self._docker_checked_ok = res.returncode == 0
        except Exception:
            self._docker_checked_ok = False
        return self._docker_checked_ok

    def probe_capability(self, *, refresh: bool = False) -> HostIsolationCapability:
        configured = (self.settings.execution_isolation_backend or "none").strip().lower()
        process_limits_ok = os.name == "nt"

        if configured == "docker":
            docker_ok = self.check_docker_available(refresh=refresh)
            if docker_ok:
                return HostIsolationCapability(
                    backend="docker",
                    isolated=True,
                    autonomous_execution_allowed=True,
                    process_limits_enforced=True,
                    filesystem_isolated=True,
                    network_isolated=True,
                    limitation="",
                )
            return HostIsolationCapability(
                backend="docker_unavailable",
                isolated=False,
                autonomous_execution_allowed=False,
                process_limits_enforced=process_limits_ok,
                filesystem_isolated=False,
                network_isolated=False,
                limitation=(
                    "EXECUTION_ISOLATION_BACKEND=docker is configured, but the Docker daemon is not reachable on this host. "
                    "Autonomous execution of untrusted code is disabled until Docker is running or human approval is granted."
                ),
            )

        return HostIsolationCapability(
            backend="none",
            isolated=False,
            autonomous_execution_allowed=bool(
                self.settings.allow_unisolated_autonomous_execution
            ),
            process_limits_enforced=process_limits_ok,
            filesystem_isolated=False,
            network_isolated=False,
            limitation=(
                "Current Windows host lacks container/VM filesystem and network isolation "
                "(no Docker daemon or WSL2 sandbox configured). Win32 Job Objects enforce "
                "memory/process/CPU limits and sanitized environment variables, but autonomous "
                "execution of untrusted code is disabled and requires explicit human approval."
            ),
        )

    def build_docker_run_argv(
        self,
        *,
        docker_exe: str,
        project_root: Path,
        inner_argv: List[str],
        network_enabled: bool = False,
    ) -> List[str]:
        """
        Construct hardened `docker run` argument vector with:
          - Dedicated non-root low-privilege UID/GID (65534:65534)
          - No outbound network (`--network=none`) by default
          - Dropped Linux capabilities and `no-new-privileges`
          - Read-only rootfs with noexec /tmp tmpfs and strict CPU/RAM/PID cgroup limits
          - Only the specific project workspace mounted at `/workspace` (no Docker socket, no .env, no host dirs)
        """
        resolved_proj = project_root.resolve()
        ws_root = self.settings.resolved_workspace_root().resolve()
        if resolved_proj != ws_root and not resolved_proj.is_relative_to(ws_root):
            raise SecurityViolationError(
                "Refusing Docker mount for path outside configured WORKSPACE_ROOT."
            )

        lim = self.limits
        cpus = max(0.25, round(lim.cpu_percent / 100.0, 2))
        cmd = [
            docker_exe,
            "run",
            "--rm",
            "--init",
            f"--network={'bridge' if network_enabled else 'none'}",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--user=65534:65534",
            "--read-only",
            "--tmpfs=/tmp:rw,noexec,nosuid,size=128m",
            f"--memory={max(128, lim.memory_limit_mb)}m",
            f"--cpus={cpus}",
            f"--pids-limit={max(8, lim.max_processes)}",
            "-e",
            "PYTHONIOENCODING=utf-8",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PIP_REQUIRE_VIRTUALENV=1",
            "-v",
            f"{resolved_proj}:/workspace:rw",
            "-w",
            "/workspace",
            self.settings.docker_sandbox_image,
            *inner_argv,
        ]
        return cmd
