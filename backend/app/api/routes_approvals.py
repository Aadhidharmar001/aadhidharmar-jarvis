from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from app.database.sqlite import utc_now_iso
from app.models.schemas import (
    ApprovalDecisionRequest,
    ApprovalRecord,
    ApprovalStatus,
    TaskStatus,
)
from app.security.auth import require_auth
from app.services.container import JarvisContainer, get_container

router = APIRouter(prefix="/api/approvals", tags=["approvals"])


@router.get("", response_model=List[ApprovalRecord])
async def list_approvals(
    status: Optional[ApprovalStatus] = Query(default=None),
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> List[ApprovalRecord]:
    return await container.db.list_approvals(status=status, limit=30)


@router.post("/{approval_id}/decide")
async def decide_approval(
    approval_id: str,
    payload: ApprovalDecisionRequest,
    actor: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> Dict[str, Any]:
    existing = await container.db.get_approval(approval_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Approval request not found.")
    if existing.status != ApprovalStatus.PENDING:
        raise HTTPException(
            status_code=409,
            detail=f"Approval already decided (status={existing.status.value}).",
        )

    new_status = (
        ApprovalStatus.APPROVED
        if payload.decision == "approve"
        else ApprovalStatus.REJECTED
    )
    decided = await container.db.decide_approval(approval_id, new_status, actor)
    assert decided is not None

    await container.audit.log(
        actor=actor,
        action="approval_decision",
        tool_name=decided.tool_name,
        parameters=decided.arguments,
        action_hash=decided.action_hash,
        decision=new_status.value,
        outcome="recorded",
        details=payload.reason,
    )

    linked_dev_run = await container.db.get_dev_run_by_task_id(decided.task_id)
    if linked_dev_run is not None:
        updated_run = await container.dev_run_manager.resume_after_approval(decided, actor)
        return {
            "approval": decided.model_dump(),
            "execution": {
                "status": updated_run.status,
                "run_id": updated_run.id,
                "reply": updated_run.summary or "",
            },
        }

    if new_status == ApprovalStatus.REJECTED:
        await container.db.update_task(
            decided.task_id,
            status=TaskStatus.CANCELLED,
            error=payload.reason or "Rejected by user.",
            completed_at=utc_now_iso(),
        )
        await container.db.add_message(
            decided.conversation_id,
            "assistant",
            f"Action `{decided.tool_name}` was rejected and will not be executed.",
            metadata={"task_id": decided.task_id, "approval_id": decided.id},
        )
        return {"approval": decided.model_dump(), "execution": {"status": "rejected"}}

    workflow = container.build_workflow()
    execution = await workflow.resume_after_approval(approval=decided, actor=actor)
    return {
        "approval": decided.model_dump(),
        "execution": {
            "status": execution["status"].value,
            "reply": execution["reply"],
        },
    }
