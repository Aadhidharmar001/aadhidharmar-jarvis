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

    task = await container.db.create_task(
        conversation_id=conv.id,
        description=payload.message[:200],
        status=TaskStatus.THINKING,
    )

    routing = await container.select_llm_for_task(
        messages=[{"role": "user", "content": payload.message}]
    )
    workflow = container.build_workflow(llm_override=routing.llm)
    result_state = await workflow.run(
        conversation_id=conv.id,
        task_id=task.id,
        user_message=payload.message,
        actor=actor,
    )

    reply = result_state.get("reply", "Task finished.")
    await container.model_router.record_tokens(
        routing.provider_name, max(1, (len(payload.message) + len(reply)) // 4)
    )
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
        plan=result_state.get("plan", []),
        tool_calls=result_state.get("tool_calls", []),
        pending_approval=result_state.get("pending_approval"),
        specialist=result_state.get("specialist", "general"),
        provider_used=routing.provider_name,
        model_used=routing.model_name,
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
