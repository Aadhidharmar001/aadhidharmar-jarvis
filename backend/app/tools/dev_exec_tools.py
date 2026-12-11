from __future__ import annotations

import json
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from app.execution.runner import ALLOWED_PYTHON_MODULES, ControlledCommandRunner
from app.models.schemas import PermissionLevel
from app.tools.registry import RegisteredTool, ToolRegistry
from app.workspace.manager import WorkspaceManager


class RunPythonProjectInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    script_path: Optional[str] = Field(default=None, max_length=300)
    module: Optional[str] = Field(default=None, max_length=64)
    args: List[str] = Field(default_factory=list, max_length=20)

    @field_validator("module")
    @classmethod
    def _validate_module_allowlist(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if cleaned not in ALLOWED_PYTHON_MODULES:
            raise ValueError(
                f"Module '{cleaned}' is not permitted in workspace_run_python; allowed={sorted(ALLOWED_PYTHON_MODULES)}."
            )
        return cleaned


class RunPytestInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    target: str = Field(default=".", max_length=300)
    args: List[str] = Field(default_factory=list, max_length=15)


class RunRuffInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    subcommand: Literal["check", "format"] = "check"
    target: str = Field(default=".", max_length=300)
    fix: bool = False


class VerifyAppInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    app_target: str = Field(default="app.main:app", max_length=120)
    probe_path: str = Field(default="/health", max_length=120)


class GitReadInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    subcommand: Literal["status", "diff", "log", "branch", "show"] = "status"
    args: List[str] = Field(default_factory=list, max_length=10)


class GitLocalInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    subcommand: Literal["init", "add", "commit", "checkout", "restore"]
    args: List[str] = Field(default_factory=list, max_length=12)


class GitRemoteInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    subcommand: Literal["push", "pull", "fetch"]
    args: List[str] = Field(default_factory=list, max_length=10)


class InstallPackagesInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    packages: List[str] = Field(..., min_length=1, max_length=20)


class RunNodeInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    tool: Literal["node", "npm"] = "npm"
    args: List[str] = Field(..., min_length=1, max_length=12)


class NpmInstallInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    packages: List[str] = Field(default_factory=list, max_length=20)


def register_dev_exec_tools(
    registry: ToolRegistry,
    workspace: WorkspaceManager,
    runner: ControlledCommandRunner,
    timeout_seconds: int = 45,
) -> None:
    """Register Phase 3 controlled execution tools bound to project workspaces."""

    async def handle_run_python(args: RunPythonProjectInput) -> str:
        _, proj_root = await workspace.resolve_project(args.project_name)
        res = await runner.run_python(
            proj_root,
            script_path=args.script_path,
            module=args.module,
            args=args.args,
        )
        return json.dumps(res, indent=2)

    async def handle_run_pytest(args: RunPytestInput) -> str:
        proj, proj_root = await workspace.resolve_project(args.project_name)
        res = await runner.run_pytest(proj_root, target=args.target, args=args.args)
        summary = res.get("test_summary", {})
        status = "passed" if summary.get("all_passed") else "failed"
        await workspace.db.update_workspace_project(
            proj.id,
            last_test_status=status,
            last_test_summary=json.dumps(summary),
        )
        return json.dumps(res, indent=2)

    async def handle_run_ruff(args: RunRuffInput) -> str:
        _, proj_root = await workspace.resolve_project(args.project_name)
        res = await runner.run_ruff(
            proj_root, subcommand=args.subcommand, target=args.target, fix=args.fix
        )
        return json.dumps(res, indent=2)

    async def handle_verify_app(args: VerifyAppInput) -> str:
        _, proj_root = await workspace.resolve_project(args.project_name)
        res = await runner.verify_asgi_app_startup(
            proj_root, app_target=args.app_target, probe_path=args.probe_path
        )
        return json.dumps(res, indent=2)

    async def handle_git_read(args: GitReadInput) -> str:
        _, proj_root = await workspace.resolve_project(args.project_name)
        res = await runner.run_git(proj_root, subcommand=args.subcommand, args=args.args)
        return json.dumps(res, indent=2)

    async def handle_git_local(args: GitLocalInput) -> str:
        _, proj_root = await workspace.resolve_project(args.project_name)
        res = await runner.run_git(proj_root, subcommand=args.subcommand, args=args.args)
        return json.dumps(res, indent=2)

    async def handle_git_remote(args: GitRemoteInput) -> str:
        _, proj_root = await workspace.resolve_project(args.project_name)
        res = await runner.run_git(proj_root, subcommand=args.subcommand, args=args.args)
        return json.dumps(res, indent=2)

    async def handle_install_packages(args: InstallPackagesInput) -> str:
        _, proj_root = await workspace.resolve_project(args.project_name)
        res = await runner.install_packages(proj_root, packages=args.packages)
        return json.dumps(res, indent=2)

    async def handle_run_node(args: RunNodeInput) -> str:
        # Force npm package installation/mutation commands through approval-gated npm_install tool
        blocked_npm = {"install", "ci", "i", "add", "update", "up", "exec", "x", "npx", "pkg", "config", "set"}
        if args.tool == "npm" and any((a or "").strip().lower() in blocked_npm for a in args.args):
            raise ValueError("Use workspace_npm_install for dependency installation (requires approval).")
        _, proj_root = await workspace.resolve_project(args.project_name)
        res = await runner.run_node_or_npm(proj_root, tool=args.tool, args=args.args)
        return json.dumps(res, indent=2)

    async def handle_npm_install(args: NpmInstallInput) -> str:
        _, proj_root = await workspace.resolve_project(args.project_name)
        res = await runner.install_npm_packages(proj_root, packages=args.packages)
        return json.dumps(res, indent=2)

    registry.register(
        RegisteredTool(
            name="workspace_run_python",
            description="Run a Python script or allowlisted module inside a project workspace.",
            input_model=RunPythonProjectInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout_seconds,
            handler=handle_run_python,
            autonomy_category="workspace_test",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_run_pytest",
            description="Run pytest inside a project workspace and return pass/fail counts and tracebacks.",
            input_model=RunPytestInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout_seconds,
            handler=handle_run_pytest,
            autonomy_category="workspace_test",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_run_ruff",
            description="Run ruff linter/formatter check inside a project workspace.",
            input_model=RunRuffInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout_seconds,
            handler=handle_run_ruff,
            autonomy_category="workspace_test",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_verify_app",
            description="Start a FastAPI/ASGI app inside the workspace on a local port, probe /health, and stop it cleanly.",
            input_model=VerifyAppInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout_seconds,
            handler=handle_verify_app,
            autonomy_category="workspace_test",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_git_read",
            description="Run read-only git commands (status, diff, log, branch, show) inside a project workspace.",
            input_model=GitReadInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout_seconds,
            handler=handle_git_read,
            autonomy_category="read",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_git_local",
            description="Run local git commands (init, add, commit, checkout, restore) inside a project workspace.",
            input_model=GitLocalInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout_seconds,
            handler=handle_git_local,
            autonomy_category="workspace_edit",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_git_remote",
            description="Run external git network commands (push, pull, fetch) — ALWAYS requires human approval.",
            input_model=GitRemoteInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout_seconds,
            handler=handle_git_remote,
            autonomy_category="sensitive",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_install_packages",
            description="Install approved Python packages into a workspace environment — ALWAYS requires human approval.",
            input_model=InstallPackagesInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=100,
            handler=handle_install_packages,
            autonomy_category="sensitive",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_run_node",
            description="Run node script or inspected npm command (--ignore-scripts) — ALWAYS requires human approval.",
            input_model=RunNodeInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout_seconds,
            handler=handle_run_node,
            autonomy_category="sensitive",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_npm_install",
            description="Run npm install inside a project workspace — ALWAYS requires human approval.",
            input_model=NpmInstallInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=100,
            handler=handle_npm_install,
            autonomy_category="sensitive",
        )
    )
