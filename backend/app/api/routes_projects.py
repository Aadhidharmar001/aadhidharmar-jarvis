from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException

from app.core.exceptions import SecurityViolationError, ToolExecutionError
from app.models.schemas import (
    CreateProjectRequest,
    DevelopProjectRequest,
    DevRunRecord,
    TaskStatus,
    UpdateProjectRequest,
    WorkspaceProjectRecord,
)
from app.security.auth import require_auth
from app.services.container import JarvisContainer, get_container

router = APIRouter(prefix="/api", tags=["projects"])


@router.get("/projects", response_model=List[WorkspaceProjectRecord])
async def list_projects(
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> List[WorkspaceProjectRecord]:
    return await container.db.list_workspace_projects(limit=50)


@router.post("/projects", response_model=WorkspaceProjectRecord)
async def create_project(
    payload: CreateProjectRequest,
    actor: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> WorkspaceProjectRecord:
    try:
        proj = await container.workspace_manager.create_project(
            name=payload.name,
            description=payload.description,
            autonomy_mode=payload.autonomy_mode,
            private_local_only=payload.private_local_only,
            init_git=payload.init_git,
        )
        await container.audit.log(
            actor=actor,
            action="project_create",
            decision="allowed",
            outcome="success",
            details=f"project={proj.name}, autonomy={proj.autonomy_mode}",
        )
        return proj
    except SecurityViolationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/projects/{project_id}")
async def get_project_details(
    project_id: str,
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        proj, _ = await container.workspace_manager.resolve_project(project_id)
        tree = await container.workspace_manager.inspect_tree(proj.name)
        runs = await container.db.list_dev_runs(project_id=proj.id, limit=10)
        return {
            "project": proj.model_dump(),
            "tree": tree.get("entries", []),
            "runs": [r.model_dump() for r in runs],
        }
    except ToolExecutionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/projects/{project_id}", response_model=WorkspaceProjectRecord)
async def update_project(
    project_id: str,
    payload: UpdateProjectRequest,
    actor: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> WorkspaceProjectRecord:
    updated = await container.db.update_workspace_project(
        project_id,
        autonomy_mode=payload.autonomy_mode,
        private_local_only=payload.private_local_only,
        description=payload.description,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Project not found.")
    await container.audit.log(
        actor=actor,
        action="project_update",
        decision="allowed",
        outcome="success",
        details=f"project={updated.name}, autonomy={updated.autonomy_mode}, private={updated.private_local_only}",
    )
    return updated


@router.post("/projects/{project_id}/develop", response_model=DevRunRecord)
async def develop_project_route(
    project_id: str,
    payload: DevelopProjectRequest,
    actor: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> DevRunRecord:
    try:
        proj, _ = await container.workspace_manager.resolve_project(project_id)
    except ToolExecutionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    conv_id = payload.conversation_id
    if not conv_id:
        conv = await container.db.create_conversation(title=f"Dev: {proj.name}")
        conv_id = conv.id

    task = await container.db.create_task(
        conversation_id=conv_id,
        description=f"[{proj.name}] {payload.goal[:180]}",
        status=TaskStatus.PLANNING,
    )

    routing = await container.select_llm_for_task(
        task_complexity="complex_dev",
        private_local_only=proj.private_local_only,
        messages=[{"role": "user", "content": payload.goal}],
    )
    await container.audit.log(
        actor=actor,
        action="dev_agent_start",
        decision="allowed",
        outcome="started",
        details=f"project={proj.name}, provider={routing.provider_name}/{routing.model_name}, route={routing.reason}",
    )

    agent = container.build_dev_agent(llm_override=routing.llm)
    return await agent.run(
        project_name=proj.name,
        goal=payload.goal,
        actor=actor,
        conversation_id=conv_id,
        task_id=task.id,
        max_steps=payload.max_steps,
    )


@router.get("/projects/{project_id}/runs", response_model=List[DevRunRecord])
async def list_project_runs(
    project_id: str,
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> List[DevRunRecord]:
    return await container.db.list_dev_runs(project_id=project_id, limit=25)


@router.get("/dev-runs/{run_id}", response_model=DevRunRecord)
async def get_dev_run(
    run_id: str,
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> DevRunRecord:
    run = await container.db.get_dev_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Development run not found.")
    return run


@router.get("/router/status")
async def get_router_status(
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> Dict[str, Any]:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    usage = await container.db.get_daily_usage(today)
    cloud_tokens = sum(
        v.get("tokens_used", 0)
        for k, v in usage.items()
        if k in ("gemini", "openai")
    )
    return {
        "runtime_provider": container.runtime_provider,
        "runtime_model": container.runtime_model,
        "model_routing_mode": container.runtime_routing_mode,
        "cloud_routing_enabled": container.runtime_cloud_enabled,
        "cloud_daily_token_budget": container.runtime_cloud_budget,
        "cloud_tokens_used_today": cloud_tokens,
        "cloud_tokens_remaining": max(0, container.runtime_cloud_budget - cloud_tokens),
        "usage_by_provider": usage,
    }
