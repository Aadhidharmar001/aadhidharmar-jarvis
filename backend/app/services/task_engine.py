from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import uuid
from typing import Any, Awaitable, Callable, Dict, Optional

from app.core.logging import redact_secrets
from app.database.sqlite import SQLiteDatabase, utc_now_iso
from app.execution.runner import ControlledCommandRunner
from app.models.schemas import TaskRecord, TaskStatus
from app.security.audit import AuditLogger

logger = logging.getLogger(__name__)

TaskRunnerFactory = Callable[[TaskRecord, asyncio.Event], Awaitable[Any]]
CancelHook = Callable[[str, str], Awaitable[None]]

TERMINAL_TASK_STATUSES = {
    TaskStatus.COMPLETED,
    TaskStatus.FAILED,
    TaskStatus.CANCELLED,
}


@dataclass(slots=True)
class TaskSubmissionResult:
    """Outcome returned by `UniversalTaskEngine.submit_task`."""

    task: TaskRecord
    result: Any = None
    deduplicated: bool = False


class UniversalTaskEngine:
    """
    Shared async execution runtime for all JARVIS specialist workflows.

    Provides durable task tracking, worker instance ownership, heartbeats,
    idempotency deduplication, coroutine and subprocess-tree cancellation,
    checkpoint resumption, and restart recovery on top of SQLite WAL + asyncio.
    """

    def __init__(
        self,
        *,
        db: SQLiteDatabase,
        audit: AuditLogger,
        command_runner: Optional[ControlledCommandRunner] = None,
        heartbeat_interval_seconds: float = 5.0,
    ) -> None:
        self.db = db
        self.audit = audit
        self.command_runner = command_runner
        self.heartbeat_interval_seconds = max(0.5, float(heartbeat_interval_seconds))
        self.worker_instance_id = f"worker-{uuid.uuid4().hex[:12]}"
        self._tasks: Dict[str, asyncio.Task[Any]] = {}
        self._cancel_events: Dict[str, asyncio.Event] = {}
        self._cancel_hooks: Dict[str, CancelHook] = {}
        self._lock = asyncio.Lock()
        self._shutting_down = False

    async def recover_interrupted_tasks(self) -> int:
        """
        Mark active in-flight tasks left over from previous backend instances as
        `interrupted` while preserving `waiting_for_approval` tasks and pending approvals.
        """
        count = await self.db.mark_interrupted_tasks(self.worker_instance_id)
        if count > 0:
            await self.audit.log(
                actor="system",
                action="task_recovery",
                decision="allowed",
                outcome="recovered",
                details=(
                    f"Marked {count} orphaned active task(s) as interrupted on boot "
                    f"(worker={self.worker_instance_id}); pending approvals preserved."
                ),
            )
            logger.warning(
                "Recovered %d orphaned active task(s) on boot as interrupted.",
                count,
            )
        return count

    def register_external_task(
        self,
        task_id: str,
        *,
        cancel_hook: Optional[CancelHook] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> None:
        """Allow sibling managers (e.g., DevRunManager) to hook into unified cancellation."""
        if cancel_hook is not None:
            self._cancel_hooks[task_id] = cancel_hook
        if cancel_event is not None:
            self._cancel_events[task_id] = cancel_event

    def unregister_external_task(self, task_id: str) -> None:
        """Remove external cancellation registration once a sibling run finishes."""
        self._cancel_hooks.pop(task_id, None)
        if task_id not in self._tasks:
            self._cancel_events.pop(task_id, None)

    def is_running(self, task_id: str) -> bool:
        """Return True if an active coroutine is currently tracked for `task_id`."""
        bg = self._tasks.get(task_id)
        return bg is not None and not bg.done()

    def get_cancel_event(self, task_id: str) -> Optional[asyncio.Event]:
        """Return the cooperative cancellation event for `task_id`, if active."""
        return self._cancel_events.get(task_id)

    async def submit_task(
        self,
        *,
        conversation_id: str,
        description: str,
        runner_factory: TaskRunnerFactory,
        interpreted_objective: Optional[str] = None,
        specialist: str = "general",
        task_kind: str = "general",
        plan: Optional[list[str]] = None,
        idempotency_key: Optional[str] = None,
        parent_task_id: Optional[str] = None,
        initial_status: TaskStatus = TaskStatus.QUEUED,
        actor: str = "user",
        background: bool = True,
    ) -> TaskSubmissionResult:
        """
        Enqueue and execute a workflow under supervision.

        If `idempotency_key` matches a previously created task, returns that
        existing task cleanly without launching duplicate execution.
        """
        async with self._lock:
            if idempotency_key:
                existing = await self.db.get_task_by_idempotency_key(idempotency_key)
                if existing is not None:
                    await self.audit.log(
                        actor=actor,
                        action="task_submit_deduplicated",
                        decision="allowed",
                        outcome="deduplicated",
                        details=(
                            f"Reused existing task {existing.id} for idempotency_key={idempotency_key}."
                        ),
                    )
                    return TaskSubmissionResult(task=existing, result=None, deduplicated=True)

            task = await self.db.create_task(
                conversation_id=conversation_id,
                description=description[:200],
                status=initial_status,
                plan=plan,
                interpreted_objective=interpreted_objective,
                specialist=specialist,
                task_kind=task_kind,
                worker_instance_id=self.worker_instance_id,
                idempotency_key=idempotency_key,
                parent_task_id=parent_task_id,
            )
            cancel_event = asyncio.Event()
            self._cancel_events[task.id] = cancel_event
            bg_task = asyncio.create_task(
                self._supervise_execution(
                    task=task,
                    cancel_event=cancel_event,
                    runner_factory=runner_factory,
                    actor=actor,
                ),
                name=f"jarvis-task-{task.id}",
            )
            self._tasks[task.id] = bg_task

        if background:
            return TaskSubmissionResult(task=task, result=None, deduplicated=False)

        result = await bg_task
        refreshed = await self.db.get_task(task.id) or task
        return TaskSubmissionResult(task=refreshed, result=result, deduplicated=False)

    async def resume_task(
        self,
        task_id: str,
        *,
        runner_factory: TaskRunnerFactory,
        actor: str = "user",
        background: bool = False,
    ) -> TaskSubmissionResult:
        """
        Resume an existing task (typically paused at `waiting_for_approval`)
        under full worker ownership, heartbeats, and cancellation tracking.
        """
        async with self._lock:
            task = await self.db.get_task(task_id)
            if task is None:
                raise KeyError(f"Task {task_id} not found.")
            if self.is_running(task_id):
                return TaskSubmissionResult(task=task, result=None, deduplicated=True)

            updated = await self.db.update_task(
                task_id,
                status=TaskStatus.EXECUTING,
                worker_instance_id=self.worker_instance_id,
                last_heartbeat_at=utc_now_iso(),
            )
            active_task = updated or task
            cancel_event = asyncio.Event()
            self._cancel_events[task_id] = cancel_event
            bg_task = asyncio.create_task(
                self._supervise_execution(
                    task=active_task,
                    cancel_event=cancel_event,
                    runner_factory=runner_factory,
                    actor=actor,
                ),
                name=f"jarvis-task-resume-{task_id}",
            )
            self._tasks[task_id] = bg_task

        if background:
            return TaskSubmissionResult(task=active_task, result=None, deduplicated=False)

        result = await bg_task
        refreshed = await self.db.get_task(task_id) or active_task
        return TaskSubmissionResult(task=refreshed, result=result, deduplicated=False)

    async def _heartbeat_loop(self, task_id: str, cancel_event: asyncio.Event) -> None:
        try:
            while not cancel_event.is_set():
                await asyncio.sleep(self.heartbeat_interval_seconds)
                if cancel_event.is_set():
                    break
                await self.db.touch_task_heartbeat(task_id, self.worker_instance_id)
        except asyncio.CancelledError:
            return

    async def _supervise_execution(
        self,
        *,
        task: TaskRecord,
        cancel_event: asyncio.Event,
        runner_factory: TaskRunnerFactory,
        actor: str,
    ) -> Any:
        heartbeat = asyncio.create_task(
            self._heartbeat_loop(task.id, cancel_event),
            name=f"jarvis-hb-{task.id}",
        )
        current_task = asyncio.current_task()
        try:
            await self.db.touch_task_heartbeat(task.id, self.worker_instance_id)
            return await runner_factory(task, cancel_event)
        except asyncio.CancelledError:
            cancel_event.set()
            if self.command_runner is not None:
                await self.command_runner.cancel_run_processes(task.id)
            latest = await self.db.get_task(task.id)
            if latest is not None and latest.status not in TERMINAL_TASK_STATUSES:
                target_status = (
                    TaskStatus.INTERRUPTED if self._shutting_down else TaskStatus.CANCELLED
                )
                reason_msg = (
                    "Interrupted by server shutdown."
                    if self._shutting_down
                    else "Cancelled by user request."
                )
                await self.db.update_task(
                    task.id,
                    status=target_status,
                    error=latest.error or reason_msg,
                    completed_at=None if self._shutting_down else utc_now_iso(),
                )
            await self.audit.log(
                actor=actor,
                action="task_interrupted" if self._shutting_down else "task_cancelled",
                decision="allowed",
                outcome="interrupted" if self._shutting_down else "cancelled",
                details=(
                    f"Task {task.id} coroutine and child processes stopped "
                    f"(shutdown={self._shutting_down})."
                ),
            )
            raise
        except Exception as exc:
            safe_err = redact_secrets(str(exc))[:1500]
            latest = await self.db.get_task(task.id)
            if latest is not None and latest.status not in TERMINAL_TASK_STATUSES:
                await self.db.update_task(
                    task.id,
                    status=TaskStatus.FAILED,
                    error=safe_err,
                    completed_at=utc_now_iso(),
                )
            await self.audit.log(
                actor=actor,
                action="task_failed",
                decision="error",
                outcome="failed",
                details=f"Task {task.id} raised unhandled error: {safe_err}",
            )
            raise
        finally:
            heartbeat.cancel()
            try:
                await heartbeat
            except asyncio.CancelledError:
                pass
            if self._tasks.get(task.id) is current_task:
                self._tasks.pop(task.id, None)
                self._cancel_events.pop(task.id, None)

    async def cancel_task(self, task_id: str, *, actor: str = "user") -> Optional[TaskRecord]:
        """
        Genuinely cancel a running or waiting task: signal its cancellation event,
        cancel its asyncio coroutine, terminate tracked child processes, invoke
        any sibling cancel hook (e.g., DevRunManager), and persist `cancelled` state.
        """
        task = await self.db.get_task(task_id)
        if task is None:
            return None

        if task.status in TERMINAL_TASK_STATUSES:
            return task

        cancel_event = self._cancel_events.get(task_id)
        if cancel_event is not None:
            cancel_event.set()

        hook = self._cancel_hooks.get(task_id)
        if hook is not None:
            try:
                await hook(task_id, actor)
            except Exception as exc:  # pragma: no cover - defensive cleanup
                logger.warning("Cancel hook error for task %s: %s", task_id, exc)

        if self.command_runner is not None:
            await self.command_runner.cancel_run_processes(task_id)

        bg_task = self._tasks.get(task_id)
        if bg_task is not None and not bg_task.done():
            bg_task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(bg_task), timeout=2.0)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass

        latest = await self.db.get_task(task_id)
        if latest is not None and latest.status in TERMINAL_TASK_STATUSES:
            return latest

        updated = await self.db.update_task(
            task_id,
            status=TaskStatus.CANCELLED,
            error=f"Task cancelled by {actor}.",
            completed_at=utc_now_iso(),
        )
        await self.audit.log(
            actor=actor,
            action="task_cancel",
            decision="allowed",
            outcome="cancelled",
            details=f"Task {task_id} cancelled by {actor}.",
        )
        return updated or latest or task

    async def shutdown(self) -> None:
        """Cancel all active background tasks and terminate child processes on server stop."""
        self._shutting_down = True
        active_items = list(self._tasks.items())
        for task_id, event in list(self._cancel_events.items()):
            event.set()
            if self.command_runner is not None:
                try:
                    await self.command_runner.cancel_run_processes(task_id)
                except Exception:
                    pass

        for _, bg_task in active_items:
            if not bg_task.done():
                bg_task.cancel()

        if active_items:
            await asyncio.gather(*(t for _, t in active_items), return_exceptions=True)

        # Mark remaining non-waiting tasks owned by this worker as interrupted cleanly.
        await self.db.mark_interrupted_tasks("shutdown-cleanup")
