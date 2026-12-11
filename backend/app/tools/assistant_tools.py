from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.core.exceptions import ToolExecutionError
from app.database.sqlite import SQLiteDatabase
from app.models.schemas import PermissionLevel, ReminderStatus
from app.services.briefing import BriefingService
from app.services.google_workspace import GoogleWorkspaceClient
from app.tools.registry import RegisteredTool, ToolRegistry


class CreateReminderInput(BaseModel):
    title: str = Field(..., min_length=1, max_length=240, description="Reminder title.")
    notes: str = Field(default="", max_length=1000)
    due_at: Optional[str] = Field(
        default=None,
        description="Optional ISO-8601 UTC timestamp (e.g. 2026-12-10T15:00:00+00:00).",
    )
    in_minutes: Optional[int] = Field(
        default=None,
        ge=1,
        le=43200,
        description="Alternatively schedule N minutes from now.",
    )
    recurrence: Literal["none", "daily", "weekly"] = "none"


class CompleteReminderInput(BaseModel):
    reminder_id: str = Field(..., min_length=4, max_length=80)


class EmptyAssistantInput(BaseModel):
    pass


class ListGmailInput(BaseModel):
    query: str = Field(default="is:unread", max_length=200)
    max_results: int = Field(default=5, ge=1, le=20)


class SendGmailInput(BaseModel):
    to: str = Field(..., min_length=3, max_length=200)
    subject: str = Field(..., min_length=1, max_length=240)
    body: str = Field(..., min_length=1, max_length=10000)


class ListCalendarInput(BaseModel):
    max_results: int = Field(default=8, ge=1, le=25)


class CreateCalendarEventInput(BaseModel):
    summary: str = Field(..., min_length=1, max_length=240)
    start_iso: str = Field(..., min_length=10, max_length=64)
    end_iso: str = Field(..., min_length=10, max_length=64)
    description: str = Field(default="", max_length=2000)


def register_assistant_tools(
    registry: ToolRegistry,
    *,
    db: SQLiteDatabase,
    briefing_service: BriefingService,
    google_client: GoogleWorkspaceClient,
    timeout_seconds: int = 20,
) -> None:
    """Register Milestone 4 personal assistant, reminder, briefing, and Google Workspace tools."""

    async def handle_create_reminder(args: CreateReminderInput) -> str:
        if args.in_minutes is not None:
            due = (datetime.now(timezone.utc) + timedelta(minutes=args.in_minutes)).isoformat()
        elif args.due_at:
            due = args.due_at.strip()
        else:
            due = (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat()

        rec = await db.create_reminder(
            title=args.title,
            notes=args.notes,
            due_at=due,
            recurrence=args.recurrence,
        )
        return json.dumps(rec.model_dump(), indent=2)

    async def handle_list_reminders(_: EmptyAssistantInput) -> str:
        items = await db.list_reminders(limit=30)
        if not items:
            return "No reminders scheduled."
        return json.dumps([r.model_dump() for r in items], indent=2)

    async def handle_complete_reminder(args: CompleteReminderInput) -> str:
        updated = await db.update_reminder_status(args.reminder_id, ReminderStatus.COMPLETED)
        if not updated:
            raise ToolExecutionError(f"Reminder '{args.reminder_id}' not found.")
        return json.dumps(updated.model_dump(), indent=2)

    async def handle_daily_briefing(_: EmptyAssistantInput) -> str:
        b = await briefing_service.generate_daily_briefing()
        return json.dumps(b.model_dump(), indent=2)

    async def handle_list_gmail(args: ListGmailInput) -> str:
        if not google_client.is_configured():
            return json.dumps(
                {
                    "configured": False,
                    "message": "Google Workspace not configured. Set GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, and GOOGLE_REFRESH_TOKEN in .env.",
                }
            )
        msgs = await google_client.list_gmail_messages(
            query=args.query, max_results=args.max_results
        )
        return json.dumps({"configured": True, "messages": msgs}, indent=2)

    async def handle_send_gmail(args: SendGmailInput) -> str:
        res = await google_client.send_gmail_message(
            to=args.to, subject=args.subject, body=args.body
        )
        return json.dumps(res, indent=2)

    async def handle_list_calendar(args: ListCalendarInput) -> str:
        if not google_client.is_configured():
            return json.dumps(
                {
                    "configured": False,
                    "message": "Google Workspace not configured. Set GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, and GOOGLE_REFRESH_TOKEN in .env.",
                }
            )
        events = await google_client.list_calendar_events(max_results=args.max_results)
        return json.dumps({"configured": True, "events": events}, indent=2)

    async def handle_create_calendar(args: CreateCalendarEventInput) -> str:
        res = await google_client.create_calendar_event(
            summary=args.summary,
            start_iso=args.start_iso,
            end_iso=args.end_iso,
            description=args.description,
        )
        return json.dumps(res, indent=2)

    registry.register(
        RegisteredTool(
            name="create_reminder",
            description="Schedule a personal reminder by due_at ISO timestamp or in_minutes from now.",
            input_model=CreateReminderInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout_seconds,
            handler=handle_create_reminder,
        )
    )
    registry.register(
        RegisteredTool(
            name="list_reminders",
            description="List upcoming, triggered, and completed personal reminders.",
            input_model=EmptyAssistantInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout_seconds,
            handler=handle_list_reminders,
        )
    )
    registry.register(
        RegisteredTool(
            name="complete_reminder",
            description="Mark a reminder as completed by reminder_id.",
            input_model=CompleteReminderInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout_seconds,
            handler=handle_complete_reminder,
        )
    )
    registry.register(
        RegisteredTool(
            name="generate_daily_briefing",
            description="Compile a live JARVIS daily briefing (telemetry, reminders, approvals, workspace).",
            input_model=EmptyAssistantInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout_seconds,
            handler=handle_daily_briefing,
        )
    )
    registry.register(
        RegisteredTool(
            name="list_gmail_messages",
            description="Read recent or matching Gmail messages via authorized OAuth2.",
            input_model=ListGmailInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout_seconds,
            handler=handle_list_gmail,
        )
    )
    registry.register(
        RegisteredTool(
            name="send_gmail_message",
            description="Send an email via authorized Gmail OAuth2. Requires human approval.",
            input_model=SendGmailInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout_seconds,
            handler=handle_send_gmail,
        )
    )
    registry.register(
        RegisteredTool(
            name="list_calendar_events",
            description="List upcoming Google Calendar events via authorized OAuth2.",
            input_model=ListCalendarInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout_seconds,
            handler=handle_list_calendar,
        )
    )
    registry.register(
        RegisteredTool(
            name="create_calendar_event",
            description="Create a Google Calendar event via authorized OAuth2. Requires human approval.",
            input_model=CreateCalendarEventInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout_seconds,
            handler=handle_create_calendar,
        )
    )
