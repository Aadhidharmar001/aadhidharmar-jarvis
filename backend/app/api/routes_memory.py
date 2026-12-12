from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from app.core.exceptions import SecurityViolationError
from app.models.schemas import MemoryCreateRequest, MemoryRecord
from app.security.auth import require_auth
from app.services.container import JarvisContainer, get_container

router = APIRouter(prefix="/api/memory", tags=["memory"])


@router.get("", response_model=List[MemoryRecord])
async def list_memories(
    q: Optional[str] = Query(default=None, max_length=200),
    include_inactive: bool = Query(default=False),
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> List[MemoryRecord]:
    return await container.memory_store.recall(
        query=q,
        limit=50,
        include_inactive=include_inactive,
    )


@router.post("", response_model=MemoryRecord)
async def create_memory(
    payload: MemoryCreateRequest,
    actor: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> MemoryRecord:
    try:
        record = await container.memory_store.remember(
            category=payload.category,
            content=payload.content,
            importance=payload.importance,
            expires_at=payload.expires_at,
            source=payload.source,
        )
        await container.audit.log(
            actor=actor,
            action="memory_create",
            decision="allowed",
            outcome="success",
            details=f"category={payload.category.value}, source={payload.source}",
        )
        return record
    except SecurityViolationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{memory_id}/restore", response_model=MemoryRecord)
async def restore_memory(
    memory_id: str,
    actor: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> MemoryRecord:
    restored = await container.memory_store.restore(memory_id)
    if not restored:
        raise HTTPException(status_code=404, detail="Memory item not found.")
    await container.audit.log(
        actor=actor,
        action="memory_restore",
        decision="allowed",
        outcome="success",
        details=f"memory_id={memory_id}",
    )
    return restored


@router.delete("/{memory_id}")
async def delete_memory(
    memory_id: str,
    actor: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> dict:
    deleted = await container.memory_store.forget(memory_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory item not found.")
    await container.audit.log(
        actor=actor,
        action="memory_delete",
        decision="allowed",
        outcome="success",
        details=f"memory_id={memory_id}",
    )
    return {"deleted": True, "id": memory_id}
