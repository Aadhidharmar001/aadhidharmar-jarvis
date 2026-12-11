from __future__ import annotations

import json
from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.models.schemas import PermissionLevel
from app.tools.registry import RegisteredTool, ToolRegistry
from app.workspace.manager import WorkspaceManager


class EmptyWorkspaceInput(BaseModel):
    pass


class CreateProjectInput(BaseModel):
    name: str = Field(..., min_length=1, max_length=64, description="Short slug name for the project.")
    description: str = Field(default="", max_length=500)
    autonomy_mode: Literal["manual", "authorized_workspace"] = "authorized_workspace"
    private_local_only: bool = True
    init_git: bool = True


class InspectTreeInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    max_entries: int = Field(default=200, ge=10, le=500)


class WorkspaceReadInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    path: str = Field(..., min_length=1, max_length=300)
    start_line: int = Field(default=1, ge=1)
    end_line: int = Field(default=250, ge=1, le=2000)


class WorkspaceMkdirInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    path: str = Field(..., min_length=1, max_length=300)


class WorkspaceWriteInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    path: str = Field(..., min_length=1, max_length=300)
    content: str = Field(..., max_length=200000)


class WorkspacePatchInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    path: str = Field(..., min_length=1, max_length=300)
    search_block: Optional[str] = Field(default=None, max_length=50000)
    replace_block: Optional[str] = Field(default=None, max_length=50000)
    unified_diff: Optional[str] = Field(default=None, max_length=80000)


class WorkspaceRenameInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    old_path: str = Field(..., min_length=1, max_length=300)
    new_path: str = Field(..., min_length=1, max_length=300)


class WorkspaceDeleteInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    path: str = Field(..., min_length=1, max_length=300)


class WorkspaceRestoreInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=80)
    checkpoint_id: str = Field(..., min_length=4, max_length=80)


def register_workspace_tools(
    registry: ToolRegistry,
    workspace: WorkspaceManager,
    timeout_seconds: int = 20,
) -> None:
    """Register Phase 2 & 5 project workspace tools with checkpointing and autonomy support."""

    async def handle_list_projects(_: EmptyWorkspaceInput) -> str:
        projects = await workspace.db.list_workspace_projects(limit=50)
        return json.dumps([p.model_dump() for p in projects], indent=2)

    async def handle_create_project(args: CreateProjectInput) -> str:
        proj = await workspace.create_project(
            name=args.name,
            description=args.description,
            autonomy_mode=args.autonomy_mode,
            private_local_only=args.private_local_only,
            init_git=args.init_git,
        )
        return json.dumps(proj.model_dump(), indent=2)

    async def handle_inspect_tree(args: InspectTreeInput) -> str:
        res = await workspace.inspect_tree(args.project_name, max_entries=args.max_entries)
        return json.dumps(res, indent=2)

    async def handle_read_file(args: WorkspaceReadInput) -> str:
        res = await workspace.read_file(
            args.project_name,
            args.path,
            start_line=args.start_line,
            end_line=args.end_line,
        )
        return json.dumps(res, indent=2)

    async def handle_mkdir(args: WorkspaceMkdirInput) -> str:
        res = await workspace.create_directory(args.project_name, args.path)
        return json.dumps(res, indent=2)

    async def handle_write_file(args: WorkspaceWriteInput) -> str:
        res = await workspace.write_file(args.project_name, args.path, args.content)
        return json.dumps(res, indent=2)

    async def handle_patch_file(args: WorkspacePatchInput) -> str:
        res = await workspace.patch_file(
            args.project_name,
            args.path,
            search_block=args.search_block,
            replace_block=args.replace_block,
            unified_diff=args.unified_diff,
        )
        return json.dumps(res, indent=2)

    async def handle_rename_file(args: WorkspaceRenameInput) -> str:
        res = await workspace.rename_file(args.project_name, args.old_path, args.new_path)
        return json.dumps(res, indent=2)

    async def handle_restore(args: WorkspaceRestoreInput) -> str:
        res = await workspace.restore_checkpoint(args.project_name, args.checkpoint_id)
        return json.dumps(res, indent=2)

    async def handle_delete_file(args: WorkspaceDeleteInput) -> str:
        res = await workspace.delete_file(args.project_name, args.path)
        return json.dumps(res, indent=2)

    registry.register(
        RegisteredTool(
            name="workspace_list_projects",
            description="List all software projects in JARVIS workspace root.",
            input_model=EmptyWorkspaceInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout_seconds,
            handler=handle_list_projects,
            autonomy_category="read",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_create_project",
            description="Create a new project directory inside WORKSPACE_ROOT with metadata and optional git init.",
            input_model=CreateProjectInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout_seconds,
            handler=handle_create_project,
            autonomy_category="standard",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_inspect_tree",
            description="List files and subdirectories inside a project workspace.",
            input_model=InspectTreeInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout_seconds,
            handler=handle_inspect_tree,
            autonomy_category="read",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_read_file",
            description="Read line-numbered file content inside a project workspace.",
            input_model=WorkspaceReadInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout_seconds,
            handler=handle_read_file,
            autonomy_category="read",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_create_directory",
            description="Create nested subdirectories inside a project workspace.",
            input_model=WorkspaceMkdirInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout_seconds,
            handler=handle_mkdir,
            autonomy_category="workspace_edit",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_write_file",
            description="Create or overwrite a file in a project workspace (saves automatic checkpoint).",
            input_model=WorkspaceWriteInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout_seconds,
            handler=handle_write_file,
            autonomy_category="workspace_edit",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_patch_file",
            description="Incrementally patch a file using exact search_block/replace_block or unified_diff (saves checkpoint).",
            input_model=WorkspacePatchInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout_seconds,
            handler=handle_patch_file,
            autonomy_category="workspace_edit",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_rename_file",
            description="Rename or move a file inside a project workspace (saves checkpoint).",
            input_model=WorkspaceRenameInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout_seconds,
            handler=handle_rename_file,
            autonomy_category="workspace_edit",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_restore_checkpoint",
            description="Restore a file from a saved .jarvis checkpoint ID.",
            input_model=WorkspaceRestoreInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout_seconds,
            handler=handle_restore,
            autonomy_category="workspace_edit",
        )
    )
    registry.register(
        RegisteredTool(
            name="workspace_delete_file",
            description="Delete a file or directory inside a project workspace (ALWAYS requires human approval).",
            input_model=WorkspaceDeleteInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout_seconds,
            handler=handle_delete_file,
            autonomy_category="sensitive",
        )
    )
