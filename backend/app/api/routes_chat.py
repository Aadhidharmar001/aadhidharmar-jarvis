from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException

from app.memory.extractor import auto_extract_and_store
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationRecord,
    MessageRecord,
    TaskStatus,
)
from app.security.auth import require_auth
from app.services.container import JarvisContainer, get_container

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    actor: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> ChatResponse:
    conv = None
    if payload.conversation_id:
        conv = await container.db.get_conversation(payload.conversation_id)
    if conv is None:
        title = payload.message.strip()[:60] or "New Session"
        conv = await container.db.create_conversation(
            title=title, conversation_id=payload.conversation_id
        )

    await container.db.add_message(
        conv.id, "user", payload.message, metadata={"voice_mode": payload.voice_mode}
    )

    if container.settings.auto_extract_memories:
        await auto_extract_and_store(payload.message, container.memory_store)

    submission, routing = await container.execute_conversation_task(
        conversation_id=conv.id,
        user_message=payload.message,
        actor=actor,
        background=payload.background,
        idempotency_key=payload.idempotency_key,
    )
    task = submission.task
    if payload.background or submission.deduplicated:
        latest = await container.db.get_task(task.id) or task
        pending_ap = (
            await container.db.get_approval(latest.approval_id)
            if latest.approval_id
            else None
        )
        reply_text = (
            "Task queued and executing in background."
            if not submission.deduplicated
            else f"Duplicate request matched existing task {latest.id} (status: {latest.status.value})."
        )
        if isinstance(latest.result, dict) and latest.result.get("reply"):
            reply_text = str(latest.result["reply"])
        elif isinstance(latest.result, str) and latest.result:
            reply_text = latest.result
        return ChatResponse(
            conversation_id=conv.id,
            task_id=latest.id,
            reply=reply_text,
            status=latest.status,
            interpreted_objective=latest.interpreted_objective,
            queued=latest.status
            in {
                TaskStatus.QUEUED,
                TaskStatus.THINKING,
                TaskStatus.PLANNING,
                TaskStatus.EXECUTING,
            },
            plan=latest.plan,
            tool_calls=latest.tool_calls,
            pending_approval=pending_ap,
            specialist=latest.specialist,
            provider_used=routing.provider_name if routing else container.runtime_provider,
            model_used=routing.model_name if routing else container.runtime_model,
        )
    result_state = submission.result
    assert routing is not None

    reply = result_state.get("reply", "Task finished.")
    used_provider = result_state.get("provider_used") or routing.provider_name
    used_model = result_state.get("model_used") or routing.model_name
    await container.db.add_message(
        conv.id,
        "assistant",
        reply,
        metadata={
            "task_id": task.id,
            "status": result_state.get("status", TaskStatus.COMPLETED).value,
            "route_reason": routing.reason,
        },
    )

    return ChatResponse(
        conversation_id=conv.id,
        task_id=task.id,
        reply=reply,
        status=result_state.get("status", TaskStatus.COMPLETED),
        interpreted_objective=result_state.get("interpreted_objective") or task.interpreted_objective,
        queued=False,
        plan=result_state.get("plan", []),
        tool_calls=result_state.get("tool_calls", []),
        pending_approval=result_state.get("pending_approval"),
        specialist=result_state.get("specialist", task.specialist or "general"),
        provider_used=used_provider,
        model_used=used_model,
    )


@router.get("/conversations", response_model=List[ConversationRecord])
async def list_conversations(
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> List[ConversationRecord]:
    return await container.db.list_conversations(limit=30)


@router.get("/conversations/{conversation_id}/messages", response_model=List[MessageRecord])
async def get_conversation_messages(
    conversation_id: str,
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> List[MessageRecord]:
    conv = await container.db.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return await container.db.list_messages(conversation_id, limit=100)
