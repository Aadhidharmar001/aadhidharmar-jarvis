from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from app.agents.specialists import SPECIALISTS
from app.models.schemas import (
    ApprovalStatus,
    DailyBriefingResponse,
    NotificationRecord,
    ReminderCreateRequest,
    ReminderRecord,
    ReminderStatus,
    ScheduledJobCreateRequest,
    ScheduledJobRecord,
)
from app.security.auth import require_auth
from app.services.container import JarvisContainer, get_container

router = APIRouter(prefix="/api", tags=["operations"])


@router.get("/briefing", response_model=DailyBriefingResponse)
async def get_daily_briefing(
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> DailyBriefingResponse:
    return await container.briefing_service.generate_daily_briefing()


@router.get("/specialists")
async def list_specialists(
    _: str = Depends(require_auth),
) -> List[Dict[str, str]]:
    return [
        {
            "name": s.name,
            "role_title": s.role_title,
            "guidance": s.guidance,
        }
        for s in SPECIALISTS.values()
    ]


@router.get("/reminders", response_model=List[ReminderRecord])
async def list_reminders(
    status: Optional[ReminderStatus] = Query(default=None),
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> List[ReminderRecord]:
    return await container.db.list_reminders(status=status, limit=50)


@router.post("/reminders", response_model=ReminderRecord)
async def create_reminder(
    payload: ReminderCreateRequest,
    actor: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> ReminderRecord:
    rec = await container.db.create_reminder(
        title=payload.title,
        notes=payload.notes,
        due_at=payload.due_at,
        recurrence=payload.recurrence,
    )
    await container.audit.log(
        actor=actor,
        action="reminder_create",
        decision="allowed",
        outcome="success",
        details=f"title={payload.title}",
    )
    return rec


@router.post("/reminders/{reminder_id}/complete", response_model=ReminderRecord)
async def complete_reminder(
    reminder_id: str,
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> ReminderRecord:
    updated = await container.db.update_reminder_status(
        reminder_id, ReminderStatus.COMPLETED
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Reminder not found.")
    return updated


@router.delete("/reminders/{reminder_id}")
async def delete_reminder(
    reminder_id: str,
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> Dict[str, Any]:
    deleted = await container.db.delete_reminder(reminder_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Reminder not found.")
    return {"deleted": True, "id": reminder_id}


@router.get("/notifications", response_model=List[NotificationRecord])
async def list_notifications(
    unread_only: bool = Query(default=False),
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> List[NotificationRecord]:
    return await container.db.list_notifications(unread_only=unread_only, limit=30)


@router.post("/notifications/{notification_id}/read")
async def mark_notification_read(
    notification_id: str,
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> Dict[str, Any]:
    ok = await container.db.mark_notification_read(notification_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Notification not found.")
    return {"read": True, "id": notification_id}


@router.get("/automations", response_model=List[ScheduledJobRecord])
async def list_automations(
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> List[ScheduledJobRecord]:
    return await container.db.list_scheduled_jobs()


@router.post("/automations", response_model=ScheduledJobRecord)
async def create_automation(
    payload: ScheduledJobCreateRequest,
    actor: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> ScheduledJobRecord:
    next_run = (
        datetime.now(timezone.utc) + timedelta(minutes=payload.interval_minutes)
    ).isoformat()
    job = await container.db.create_scheduled_job(
        name=payload.name,
        job_type=payload.job_type,
        interval_minutes=payload.interval_minutes,
        payload=payload.payload,
        next_run_at=next_run,
        enabled=payload.enabled,
    )
    await container.audit.log(
        actor=actor,
        action="automation_create",
        decision="allowed",
        outcome="success",
        details=f"name={payload.name}, type={payload.job_type}",
    )
    return job


@router.post("/automations/{job_id}/run")
async def run_automation_now(
    job_id: str,
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> Dict[str, Any]:
    jobs = await container.db.list_scheduled_jobs()
    target = next((j for j in jobs if j.id == job_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Automation job not found.")
    return await container.scheduler.run_job(target)


@router.delete("/automations/{job_id}")
async def delete_automation(
    job_id: str,
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> Dict[str, Any]:
    deleted = await container.db.delete_scheduled_job(job_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Automation job not found.")
    return {"deleted": True, "id": job_id}


@router.get("/events")
async def stream_hud_events(
    request: Request,
    once: bool = Query(default=False),
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> StreamingResponse:
    """Server-Sent Events stream for real-time tasks, notifications & pending approvals."""

    async def _build_payload() -> str:
        unread = await container.db.list_notifications(unread_only=True, limit=10)
        pending_approvals = await container.db.list_approvals(
            status=ApprovalStatus.PENDING, limit=20
        )
        active_tasks = await container.db.list_active_tasks(limit=20)
        return json.dumps(
            {
                "unread_notifications": len(unread),
                "pending_approvals": len(pending_approvals),
                "active_tasks_count": len(active_tasks),
                "active_tasks": [
                    {
                        "id": t.id,
                        "status": t.status.value,
                        "progress": t.progress,
                        "specialist": t.specialist,
                        "task_kind": t.task_kind,
                        "interpreted_objective": t.interpreted_objective or t.description,
                        "plan": t.plan[:5],
                        "tool_calls": [
                            {"tool_name": c.tool_name, "status": c.status}
                            for c in t.tool_calls[-4:]
                        ],
                    }
                    for t in active_tasks
                ],
                "latest_notification": unread[0].model_dump() if unread else None,
            }
        )

    async def _event_stream() -> AsyncIterator[str]:
        last_payload = ""
        while not await request.is_disconnected():
            payload = await _build_payload()
            if payload != last_payload:
                last_payload = payload
                yield f"data: {payload}\n\n"
            else:
                yield ": keepalive\n\n"
            if once:
                break
            await asyncio.sleep(2.0)

    return StreamingResponse(_event_stream(), media_type="text/event-stream")
