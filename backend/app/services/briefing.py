from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Dict, List

from app.database.sqlite import SQLiteDatabase
from app.memory.store import MemoryStore
from app.models.schemas import ApprovalStatus, DailyBriefingResponse, ReminderStatus
from app.services.google_workspace import GoogleWorkspaceClient
from app.tools.desktop_tools import collect_system_telemetry_sync


class BriefingService:
    """Generates proactive JARVIS tactical daily briefings across telemetry, reminders, and workspace."""

    def __init__(
        self,
        *,
        db: SQLiteDatabase,
        memory_store: MemoryStore,
        google_client: GoogleWorkspaceClient,
    ) -> None:
        self.db = db
        self.memory_store = memory_store
        self.google_client = google_client

    async def generate_daily_briefing(self) -> DailyBriefingResponse:
        now_iso = datetime.now(timezone.utc).isoformat()
        telemetry = await asyncio.to_thread(collect_system_telemetry_sync)
        pending_reminders = await self.db.list_reminders(status=ReminderStatus.PENDING, limit=10)
        triggered_reminders = await self.db.list_reminders(status=ReminderStatus.TRIGGERED, limit=10)
        all_reminders = triggered_reminders + pending_reminders
        pending_approvals = await self.db.list_approvals(status=ApprovalStatus.PENDING, limit=20)
        recent_tasks = await self.db.list_tasks(limit=10)
        memories = await self.memory_store.recall(limit=5)

        google_connected = self.google_client.is_configured()
        upcoming_events: List[Dict[str, Any]] = []
        unread_emails: List[Dict[str, Any]] = []
        if google_connected:
            try:
                upcoming_events = await self.google_client.list_calendar_events(max_results=5)
            except Exception:
                upcoming_events = []
            try:
                unread_emails = await self.google_client.list_gmail_messages(
                    query="is:unread", max_results=5
                )
            except Exception:
                unread_emails = []

        lines = [
            f"JARVIS Tactical Briefing ({now_iso[:19]}Z):",
            f"- System Telemetry: CPU {telemetry.get('cpu_percent')}% | RAM {telemetry.get('ram_percent')}% ({telemetry.get('ram_used_gb')}/{telemetry.get('ram_total_gb')} GB)",
            f"- Pending Approvals: {len(pending_approvals)} | Active/Due Reminders: {len(all_reminders)}",
        ]
        if all_reminders:
            rem_preview = "; ".join(f"{r.title} ({r.due_at[:16]})" for r in all_reminders[:4])
            lines.append(f"- Reminders: {rem_preview}")
        if memories:
            mem_preview = "; ".join(m.content[:70] for m in memories[:3])
            lines.append(f"- Key Context: {mem_preview}")
        if google_connected:
            lines.append(
                f"- Google Workspace: {len(upcoming_events)} upcoming event(s), {len(unread_emails)} unread email(s)."
            )
        else:
            lines.append("- Google Workspace: Not configured (optional Gmail/Calendar OAuth2).")

        return DailyBriefingResponse(
            generated_at=now_iso,
            summary="\n".join(lines),
            telemetry=telemetry,
            pending_reminders=all_reminders,
            pending_approvals_count=len(pending_approvals),
            recent_tasks_count=len(recent_tasks),
            google_workspace_connected=google_connected,
            upcoming_events=upcoming_events,
            unread_emails=unread_emails,
        )
