from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException

from app.database.sqlite import utc_now_iso
from app.models.schemas import TaskRecord, TaskStatus
from app.security.auth import require_auth
from app.services.container import JarvisContainer, get_container

router = APIRouter(prefix="/api/tasks", tags=["tasks"])


@router.get("", response_model=List[TaskRecord])
async def list_tasks(
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> List[TaskRecord]:
    return await container.db.list_tasks(limit=30)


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
    task = await container.db.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found.")
    updated = await container.db.update_task(
        task_id,
        status=TaskStatus.CANCELLED,
        completed_at=utc_now_iso(),
    )
    await container.audit.log(
        actor=actor,
        action="task_cancel",
        decision="allowed",
        outcome="cancelled",
        details=f"Task {task_id} cancelled by {actor}.",
    )
    assert updated is not None
    return updated
