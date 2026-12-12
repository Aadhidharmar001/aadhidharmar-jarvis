from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException

from app.models.schemas import TaskExecuteRequest, TaskRecord
from app.security.auth import require_auth
from app.services.container import JarvisContainer, get_container

router = APIRouter(prefix="/api/tasks", tags=["tasks"])


@router.get("", response_model=List[TaskRecord])
async def list_tasks(
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> List[TaskRecord]:
    return await container.db.list_tasks(limit=30)


@router.post("/execute", response_model=TaskRecord)
async def execute_task(
    payload: TaskExecuteRequest,
    actor: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> TaskRecord:
    return await container.start_autonomous_task(
        goal=payload.goal,
        actor=actor,
        conversation_id=payload.conversation_id,
        specialist_hint=payload.specialist_hint,
        idempotency_key=payload.idempotency_key,
    )


@router.get("/{task_id}", response_model=TaskRecord)
async def get_task(
    task_id: str,
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> TaskRecord:
    task = await container.db.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found.")
    return task


@router.post("/{task_id}/cancel", response_model=TaskRecord)
async def cancel_task(
    task_id: str,
    actor: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> TaskRecord:
    cancelled = await container.task_engine.cancel_task(task_id, actor=actor)
    if cancelled is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    return cancelled
