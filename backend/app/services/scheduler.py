from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional

from app.database.sqlite import SQLiteDatabase
from app.memory.rag import DocumentRAGService
from app.models.schemas import ReminderStatus, ScheduledJobRecord
from app.services.briefing import BriefingService
from app.tools.desktop_tools import collect_system_telemetry_sync

logger = logging.getLogger(__name__)


def _parse_iso_utc(raw: str) -> Optional[datetime]:
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


class ProactiveScheduler:
    """Background loop for due reminders, recurring automations, and proactive notifications."""

    def __init__(
        self,
        *,
        db: SQLiteDatabase,
        briefing_service: BriefingService,
        rag_service: DocumentRAGService,
        interval_seconds: int = 15,
    ) -> None:
        self.db = db
        self.briefing_service = briefing_service
        self.rag_service = rag_service
        self.interval_seconds = max(2, interval_seconds)
        self._task: Optional[asyncio.Task[None]] = None
        self._stop_event = asyncio.Event()
        self._last_alert_at: Dict[str, float] = {}
        self.alert_cooldown_seconds: int = 1800

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="jarvis-scheduler")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.tick()
            except Exception as exc:
                logger.warning("Scheduler tick error: %s", exc)
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=self.interval_seconds
                )
            except asyncio.TimeoutError:
                continue

    async def tick(self) -> dict:
        """Process all due reminders and enabled scheduled jobs once."""
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        triggered_reminders = 0
        ran_jobs = 0

        pending = await self.db.list_reminders(status=ReminderStatus.PENDING, limit=100)
        for rem in pending:
            due_dt = _parse_iso_utc(rem.due_at)
            if due_dt is None or due_dt > now:
                continue

            await self.db.add_notification(
                kind="reminder",
                title=f"Reminder: {rem.title}",
                message=rem.notes or f"Scheduled for {rem.due_at}",
            )
            if rem.recurrence == "daily":
                next_due = (due_dt + timedelta(days=1)).isoformat()
                await self.db.update_reminder_status(
                    rem.id,
                    ReminderStatus.PENDING,
                    triggered_at=now_iso,
                    next_due_at=next_due,
                )
            elif rem.recurrence == "weekly":
                next_due = (due_dt + timedelta(weeks=1)).isoformat()
                await self.db.update_reminder_status(
                    rem.id,
                    ReminderStatus.PENDING,
                    triggered_at=now_iso,
                    next_due_at=next_due,
                )
            else:
                await self.db.update_reminder_status(
                    rem.id,
                    ReminderStatus.TRIGGERED,
                    triggered_at=now_iso,
                )
            triggered_reminders += 1

        jobs = await self.db.list_scheduled_jobs()
        for job in jobs:
            if not job.enabled:
                continue
            next_dt = _parse_iso_utc(job.next_run_at)
            if next_dt is None or next_dt > now:
                continue
            await self.run_job(job, now=now)
            ran_jobs += 1

        health_alerts = await self.check_system_alerts()
        expired_memories = await self.db.prune_expired_memories()
        return {
            "triggered_reminders": triggered_reminders,
            "ran_jobs": ran_jobs,
            "health_alerts": health_alerts,
            "expired_memories": expired_memories,
        }

    async def check_system_alerts(
        self, telemetry_override: Optional[Dict[str, object]] = None
    ) -> int:
        """Emit proactive notifications when host RAM is critical or battery is low."""
        telemetry = (
            telemetry_override
            if telemetry_override is not None
            else await asyncio.to_thread(collect_system_telemetry_sync)
        )
        now_mono = time.monotonic()
        emitted = 0

        ram = telemetry.get("ram_percent")
        if isinstance(ram, (int, float)) and ram >= 92.0:
            last = self._last_alert_at.get("high_ram", 0.0)
            if last == 0.0 or (now_mono - last) >= self.alert_cooldown_seconds:
                await self.db.add_notification(
                    kind="system_alert",
                    title=f"High Memory Usage ({ram}%)",
                    message=(
                        f"Host RAM usage reached {ram}% "
                        f"({telemetry.get('ram_used_gb')}/{telemetry.get('ram_total_gb')} GB)."
                    ),
                )
                self._last_alert_at["high_ram"] = now_mono
                emitted += 1

        batt = telemetry.get("battery_percent")
        plugged = telemetry.get("power_plugged")
        if (
            isinstance(batt, (int, float))
            and batt <= 15.0
            and plugged is False
        ):
            last = self._last_alert_at.get("low_battery", 0.0)
            if last == 0.0 or (now_mono - last) >= self.alert_cooldown_seconds:
                await self.db.add_notification(
                    kind="system_alert",
                    title=f"Low Battery Alert ({batt}%)",
                    message="Battery is critically low and AC power is disconnected.",
                )
                self._last_alert_at["low_battery"] = now_mono
                emitted += 1

        return emitted

    async def run_job(
        self, job: ScheduledJobRecord, *, now: Optional[datetime] = None
    ) -> dict:
        ts = now or datetime.now(timezone.utc)
        now_iso = ts.isoformat()
        next_iso = (ts + timedelta(minutes=job.interval_minutes)).isoformat()
        outcome: dict = {"job_id": job.id, "job_type": job.job_type}

        if job.job_type == "daily_briefing":
            briefing = await self.briefing_service.generate_daily_briefing()
            await self.db.add_notification(
                kind="briefing",
                title=f"Proactive Briefing: {job.name}",
                message=briefing.summary,
            )
            outcome["summary"] = briefing.summary
        elif job.job_type == "knowledge_sync":
            res = await self.rag_service.ingest_directory("")
            if res.get("indexed_count", 0) > 0:
                await self.db.add_notification(
                    kind="rag_sync",
                    title=f"Knowledge Sync: {job.name}",
                    message=f"Indexed {res['indexed_count']} new/updated document(s).",
                )
            outcome.update(res)
        else:
            await self.db.add_notification(
                kind="automation",
                title=f"Automation: {job.name}",
                message=str(job.payload.get("message") or f"Executed {job.job_type}"),
            )

        await self.db.update_scheduled_job_run(
            job.id, last_run_at=now_iso, next_run_at=next_iso
        )
        return outcome
