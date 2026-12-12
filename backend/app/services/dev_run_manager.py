from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

from app.core.exceptions import ToolExecutionError
from app.database.sqlite import utc_now_iso
from app.models.schemas import (
    ApprovalRecord,
    ApprovalStatus,
    DevRunRecord,
    TaskStatus,
)
from app.agents.dev_agent import detect_requires_app_verification

if TYPE_CHECKING:
    from app.services.container import JarvisContainer

logger = logging.getLogger(__name__)


class DuplicateDevRunError(Exception):
    """Raised when attempting to start a second active run for the same project."""

    def __init__(self, active_run: DevRunRecord) -> None:
        self.active_run = active_run
        super().__init__(
            f"Project '{active_run.project_id}' already has an active development run "
            f"(run_id={active_run.id}, status={active_run.status})."
        )


class DevRunManager:
    """
    Coordinates durable background autonomous development runs independently
    of HTTP request lifetimes, preventing duplicate execution, supporting cancellation,
    handling approval pause/resume, and marking backend-restarted jobs as interrupted.
    """

    def __init__(self, container_getter: Callable[[], "JarvisContainer"]) -> None:
        self._get_container = container_getter
        self._tasks: Dict[str, asyncio.Task[Any]] = {}
        self._cancel_events: Dict[str, asyncio.Event] = {}
        self._project_locks: Dict[str, asyncio.Lock] = {}

    def _lock_for(self, project_id: str) -> asyncio.Lock:
        lock = self._project_locks.get(project_id)
        if lock is None:
            lock = asyncio.Lock()
            self._project_locks[project_id] = lock
        return lock

    async def recover_interrupted_runs(self) -> int:
        c = self._get_container()
        recovered = await c.db.mark_interrupted_dev_runs()
        if recovered:
            logger.warning(
                "Marked %d unfinished development run(s) as 'interrupted' on startup.",
                recovered,
            )
            await c.audit.log(
                actor="system",
                action="dev_run_recovery",
                decision="allowed",
                outcome="interrupted_recovered",
                details=f"Recovered {recovered} interrupted dev run(s).",
            )
        return recovered

    async def shutdown(self) -> None:
        c = self._get_container()
        for run_id, ev in list(self._cancel_events.items()):
            ev.set()
            await c.command_runner.cancel_run_processes(run_id)
        for run_id, task in list(self._tasks.items()):
            if not task.done():
                task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        self._tasks.clear()
        self._cancel_events.clear()
        await c.db.mark_interrupted_dev_runs()

    async def start_run(
        self,
        *,
        project_id_or_name: str,
        goal: str,
        actor: str,
        conversation_id: Optional[str] = None,
        max_steps: Optional[int] = None,
    ) -> DevRunRecord:
        c = self._get_container()
        proj, proj_root = await c.workspace_manager.resolve_project(project_id_or_name)
        lock = self._lock_for(proj.id)

        async with lock:
            active = await c.db.get_active_dev_run(proj.id)
            if active is not None:
                raise DuplicateDevRunError(active)

            conv_id = conversation_id
            if not conv_id:
                conv = await c.db.create_conversation(title=f"Dev: {proj.name}")
                conv_id = conv.id

            task = await c.db.create_task(
                conversation_id=conv_id,
                description=f"[{proj.name}] {goal[:180]}",
                status=TaskStatus.PLANNING,
                interpreted_objective=goal[:500],
                specialist="coding",
                task_kind="dev_run",
                worker_instance_id=c.task_engine.worker_instance_id,
            )
            requires_app = detect_requires_app_verification(goal, proj_root)
            run_rec = await c.db.create_dev_run(
                project_id=proj.id,
                goal=goal,
                task_id=task.id,
                status="queued",
                phase="queued",
                requires_app_verification=requires_app,
            )

            routing = await c.select_llm_for_task(
                task_complexity="complex_dev",
                private_local_only=proj.private_local_only,
                messages=[{"role": "user", "content": goal}],
            )
            await c.audit.log(
                actor=actor,
                action="dev_agent_start",
                decision="allowed",
                outcome="queued",
                details=f"run_id={run_rec.id}, project={proj.name}, provider={routing.provider_name}/{routing.model_name}, route={routing.reason}",
            )

            cancel_ev = asyncio.Event()
            self._cancel_events[run_rec.id] = cancel_ev
            agent = c.build_dev_agent(llm_override=routing.llm)

            async def _runner() -> None:
                try:
                    await agent.run(
                        project_name=proj.name,
                        goal=goal,
                        actor=actor,
                        conversation_id=conv_id,
                        task_id=task.id,
                        max_steps=max_steps,
                        existing_run_id=run_rec.id,
                        cancel_event=cancel_ev,
                    )
                except asyncio.CancelledError:
                    await c.command_runner.cancel_run_processes(run_rec.id)
                except Exception as exc:
                    logger.exception("Background DevRun %s failed unexpectedly", run_rec.id)
                    now = utc_now_iso()
                    await c.db.update_dev_run(
                        run_rec.id,
                        status="failed",
                        phase="failed",
                        errors=[f"Background runner error: {exc}"],
                        summary=f"Background runner error: {exc}",
                        completed_at=now,
                    )
                    await c.db.update_task(
                        task.id,
                        status=TaskStatus.FAILED,
                        error=str(exc),
                        completed_at=now,
                    )
                finally:
                    self._tasks.pop(run_rec.id, None)
                    self._cancel_events.pop(run_rec.id, None)
                    c.task_engine.unregister_external_task(task.id)

            c.task_engine.register_external_task(
                task.id,
                cancel_hook=lambda _tid, act: self.cancel_run(run_rec.id, actor=act),
                cancel_event=cancel_ev,
            )
            bg_task = asyncio.create_task(_runner(), name=f"jarvis-dev-run-{run_rec.id}")
            self._tasks[run_rec.id] = bg_task
            return run_rec

    async def cancel_run(self, run_id: str, actor: str = "user") -> DevRunRecord:
        c = self._get_container()
        run = await c.db.get_dev_run(run_id)
        if not run:
            raise ToolExecutionError(f"Development run '{run_id}' not found.")

        if run.status in ("completed", "failed", "cancelled", "interrupted"):
            return run

        ev = self._cancel_events.get(run_id)
        if ev:
            ev.set()

        await c.db.update_dev_run(run_id, status="cancelling", phase="cancelling")
        await c.command_runner.cancel_run_processes(run_id)

        bg = self._tasks.get(run_id)
        if bg and not bg.done():
            bg.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(bg), timeout=2.0)
            except Exception:
                pass

        now = utc_now_iso()
        reason = f"Cancelled by {actor}."
        errors = list(run.errors)
        if reason not in errors:
            errors.append(reason)
        updated = await c.db.update_dev_run(
            run_id,
            status="cancelled",
            phase="cancelled",
            errors=errors,
            summary=reason,
            completed_at=now,
        )
        if run.task_id:
            await c.db.update_task(
                run.task_id,
                status=TaskStatus.CANCELLED,
                error=reason,
                completed_at=now,
            )
        await c.audit.log(
            actor=actor,
            action="dev_run_cancel",
            decision="allowed",
            outcome="cancelled",
            details=f"run_id={run_id}",
        )
        assert updated is not None
        return updated

    async def resume_after_approval(
        self, approval: ApprovalRecord, actor: str
    ) -> DevRunRecord:
        c = self._get_container()
        run = await c.db.get_dev_run_by_task_id(approval.task_id)
        if not run:
            raise ToolExecutionError(f"No development run linked to approval task '{approval.task_id}'.")

        if approval.status == ApprovalStatus.REJECTED:
            now = utc_now_iso()
            msg = f"Tool '{approval.tool_name}' was rejected by {actor}."
            errors = list(run.errors) + [msg]
            updated = await c.db.update_dev_run(
                run.id,
                status="cancelled",
                phase="cancelled",
                errors=errors,
                summary=msg,
                completed_at=now,
            )
            if run.task_id:
                await c.db.update_task(
                    run.task_id,
                    status=TaskStatus.CANCELLED,
                    error=msg,
                    completed_at=now,
                )
            assert updated is not None
            return updated

        proj, _ = await c.workspace_manager.resolve_project(run.project_id)
        snap = run.state_snapshot or {}
        if not snap.get("pending_tool_name"):
            raise ToolExecutionError("Paused DevRun has no pending tool snapshot to resume.")

        routing = await c.select_llm_for_task(
            task_complexity="complex_dev",
            private_local_only=proj.private_local_only,
            messages=[{"role": "user", "content": run.goal}],
        )
        cancel_ev = asyncio.Event()
        self._cancel_events[run.id] = cancel_ev
        agent = c.build_dev_agent(llm_override=routing.llm)

        queued = await c.db.update_dev_run(
            run.id,
            status="running",
            phase="resuming",
            summary=f"Approved `{approval.tool_name}`; resuming development run.",
        )

        async def _resume_runner() -> None:
            try:
                await agent.run(
                    project_name=proj.name,
                    goal=run.goal,
                    actor=actor,
                    conversation_id=approval.conversation_id,
                    task_id=run.task_id,
                    existing_run_id=run.id,
                    resume_state=snap,
                    initial_approval=approval,
                    cancel_event=cancel_ev,
                )
            except asyncio.CancelledError:
                await c.command_runner.cancel_run_processes(run.id)
            except Exception as exc:
                now = utc_now_iso()
                await c.db.update_dev_run(
                    run.id,
                    status="failed",
                    phase="failed",
                    errors=list(run.errors) + [f"Resume error: {exc}"],
                    summary=f"Resume error: {exc}",
                    completed_at=now,
                )
                if run.task_id:
                    await c.db.update_task(
                        run.task_id,
                        status=TaskStatus.FAILED,
                        error=str(exc),
                        completed_at=now,
                    )
            finally:
                self._tasks.pop(run.id, None)
                self._cancel_events.pop(run.id, None)
                if run.task_id:
                    c.task_engine.unregister_external_task(run.task_id)

        if run.task_id:
            await c.db.update_task(
                run.task_id,
                worker_instance_id=c.task_engine.worker_instance_id,
                last_heartbeat_at=utc_now_iso(),
            )
            c.task_engine.register_external_task(
                run.task_id,
                cancel_hook=lambda _tid, act: self.cancel_run(run.id, actor=act),
                cancel_event=cancel_ev,
            )
        bg_task = asyncio.create_task(_resume_runner(), name=f"jarvis-dev-resume-{run.id}")
        self._tasks[run.id] = bg_task
        assert queued is not None
        return queued
