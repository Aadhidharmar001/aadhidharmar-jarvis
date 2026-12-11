from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.supervisor import parse_supervisor_json
from app.core.exceptions import (
    ApprovalRequiredError,
    LLMProviderError,
    SecurityViolationError,
    ToolExecutionError,
)
from app.database.sqlite import SQLiteDatabase, utc_now_iso
from app.models.schemas import ApprovalRecord, DevRunRecord, TaskStatus
from app.services.llm_provider import LLMProvider, LLMToolCall
from app.tools.registry import ToolRegistry
from app.workspace.manager import WorkspaceManager

DEV_AGENT_SYSTEM_PROMPT = """You are JARVIS Autonomous Software Engineer working inside an authorized project workspace.
Project Name: {project_name}
Project Root: {project_root}
Autonomy Mode: {autonomy_mode}

Your mission is to plan, scaffold, write, lint/test, debug, verify app startup, and deliver a complete, working project.

Strict Rules:
1. Execute ONE tool call per turn using only exact schema parameters — always pass `project_name: "{project_name}"`.
2. Write real files inside `{project_name}` with `workspace_write_file` or `workspace_patch_file`; never fabricate file creation or test results.
3. Before finishing any build, you MUST run `workspace_run_pytest` and (for servers/APIs) `workspace_verify_app` to prove the application starts and all tests pass AFTER your final code change.
4. If tests fail, read the failure traceback, fix the code, and re-run `workspace_run_pytest`.
5. Only output your final plain summary (with no tool call) AFTER tests pass or when blocked by missing requirements or approval.
"""

DEV_TEXT_FALLBACK_SUFFIX = """
Available Tools: {tool_names}
If calling a tool via JSON text instead of native tool calls, output ONLY valid JSON:
{{"action": "call_tool", "phase": "coding|testing|debugging|verifying", "plan": ["..."], "tool_name": "...", "arguments": {{}}, "reason": "..."}}
Or when finished:
{{"action": "respond", "phase": "completed", "plan": ["..."], "reply": "Verified summary of files created, commands run, and test results."}}
"""

DEV_TOOL_NAMES = {
    "workspace_inspect_tree",
    "workspace_read_file",
    "workspace_create_directory",
    "workspace_write_file",
    "workspace_patch_file",
    "workspace_rename_file",
    "workspace_restore_checkpoint",
    "workspace_delete_file",
    "workspace_run_python",
    "workspace_run_pytest",
    "workspace_run_ruff",
    "workspace_verify_app",
    "workspace_git_read",
    "workspace_git_local",
    "workspace_install_packages",
}

_APP_KEYWORDS = (
    "fastapi",
    "uvicorn",
    "flask",
    "starlette",
    "django",
    "rest api",
    "web app",
    "http server",
    "asgi",
)
_FILE_MUTATION_TOOLS = {
    "workspace_write_file",
    "workspace_patch_file",
    "workspace_rename_file",
    "workspace_restore_checkpoint",
    "workspace_delete_file",
    "workspace_install_packages",
    "workspace_npm_install",
}
_CMD_RECORD_TOOLS = {
    "workspace_run_pytest",
    "workspace_run_ruff",
    "workspace_run_python",
    "workspace_verify_app",
    "workspace_git_read",
    "workspace_git_local",
    "workspace_git_remote",
    "workspace_install_packages",
    "workspace_npm_install",
    "workspace_run_node",
}


def detect_requires_app_verification(goal: str, project_root: Path) -> bool:
    low_goal = (goal or "").lower()
    if any(k in low_goal for k in _APP_KEYWORDS):
        return True
    try:
        for py_file in project_root.rglob("*.py"):
            rel_parts = py_file.relative_to(project_root).parts
            if any(p in {".git", ".venv", ".jarvis", "__pycache__"} for p in rel_parts):
                continue
            txt = py_file.read_text(encoding="utf-8", errors="ignore")[:8000]
            if any(marker in txt for marker in ("FastAPI(", "Flask(", "Starlette(", "uvicorn.run(")):
                return True
    except Exception:
        pass
    return False


class DevState(TypedDict, total=False):
    run_id: str
    project_id: str
    project_name: str
    project_root: str
    autonomy_mode: str
    task_id: Optional[str]
    conversation_id: str
    actor: str
    goal: str
    max_steps: int
    max_debug_iterations: int
    step_count: int
    debug_attempts: int
    correction_retries: int
    phase: str
    plan: List[str]
    history: List[Dict[str, str]]
    files_modified: List[str]
    commands_executed: List[Dict[str, Any]]
    test_results: Optional[Dict[str, Any]]
    tests_stale: bool
    app_verified: bool
    requires_app_verification: bool
    errors: List[str]
    pending_tool_name: Optional[str]
    pending_tool_args: Dict[str, Any]
    pending_tool_reason: Optional[str]
    resume_pending: bool
    action: str
    status: str
    summary: str


def _snapshot_state(state: DevState) -> Dict[str, Any]:
    return {
        "project_id": state.get("project_id"),
        "project_name": state.get("project_name"),
        "project_root": state.get("project_root"),
        "autonomy_mode": state.get("autonomy_mode"),
        "task_id": state.get("task_id"),
        "conversation_id": state.get("conversation_id"),
        "actor": state.get("actor"),
        "goal": state.get("goal"),
        "max_steps": state.get("max_steps"),
        "max_debug_iterations": state.get("max_debug_iterations"),
        "step_count": state.get("step_count", 0),
        "debug_attempts": state.get("debug_attempts", 0),
        "correction_retries": state.get("correction_retries", 0),
        "phase": state.get("phase", "planning"),
        "plan": state.get("plan", []),
        "history": state.get("history", [])[-20:],
        "files_modified": state.get("files_modified", []),
        "commands_executed": state.get("commands_executed", [])[-30:],
        "test_results": state.get("test_results"),
        "tests_stale": bool(state.get("tests_stale", False)),
        "app_verified": bool(state.get("app_verified", False)),
        "requires_app_verification": bool(state.get("requires_app_verification", False)),
        "errors": state.get("errors", [])[-20:],
        "pending_tool_name": state.get("pending_tool_name"),
        "pending_tool_args": state.get("pending_tool_args") or {},
        "pending_tool_reason": state.get("pending_tool_reason"),
    }


class DevAgent:
    """LangGraph autonomous software engineering agent with durable state & strict verification."""

    def __init__(
        self,
        *,
        db: SQLiteDatabase,
        workspace: WorkspaceManager,
        tool_registry: ToolRegistry,
        llm: LLMProvider,
        temperature: float = 0.15,
        max_steps: int = 24,
        max_debug_iterations: int = 4,
    ) -> None:
        self.db = db
        self.workspace = workspace
        self.tool_registry = tool_registry
        self.llm = llm
        self.temperature = temperature
        self.max_steps = max(2, max_steps)
        self.max_debug_iterations = max(1, max_debug_iterations)
        self._cancel_events: Dict[str, asyncio.Event] = {}
        self._initial_approvals: Dict[str, ApprovalRecord] = {}
        self._graph = self._build_graph()

    def _build_graph(self):
        g = StateGraph(DevState)
        g.add_node("plan_step", self._node_plan_step)
        g.add_node("exec_step", self._node_exec_step)
        g.add_node("finalize", self._node_finalize)

        g.add_conditional_edges(
            START,
            lambda st: "exec_step" if st.get("resume_pending") else "plan_step",
            {"exec_step": "exec_step", "plan_step": "plan_step"},
        )
        g.add_conditional_edges(
            "plan_step",
            self._route_after_plan,
            {"exec_step": "exec_step", "retry_plan": "plan_step", "finalize": "finalize", "end": END},
        )
        g.add_conditional_edges(
            "exec_step",
            self._route_after_exec,
            {"plan_step": "plan_step", "finalize": "finalize", "end": END},
        )
        g.add_edge("finalize", END)
        return g.compile()

    def _is_cancelled(self, state: DevState) -> bool:
        ev = self._cancel_events.get(state.get("run_id", ""))
        return bool(ev and ev.is_set())

    async def _mark_cancelled(self, state: DevState, reason: str = "Development run cancelled by user.") -> DevState:
        now = utc_now_iso()
        errors = list(state.get("errors", []))
        if reason not in errors:
            errors.append(reason)
        await self.db.update_dev_run(
            state["run_id"],
            status="cancelled",
            phase="cancelled",
            errors=errors,
            summary=reason,
            completed_at=now,
        )
        if state.get("task_id"):
            await self.db.update_task(
                state["task_id"],
                status=TaskStatus.CANCELLED,
                error=reason,
                completed_at=now,
            )
        return {"action": "end", "status": "cancelled", "errors": errors, "summary": reason}

    async def _node_plan_step(self, state: DevState) -> DevState:
        if self._is_cancelled(state):
            return await self._mark_cancelled(state)

        step_count = state.get("step_count", 0)
        if step_count >= state.get("max_steps", self.max_steps):
            return {"action": "finalize", "status": "budget_exhausted"}

        sys_prompt = DEV_AGENT_SYSTEM_PROMPT.format(
            project_name=state["project_name"],
            project_root=state["project_root"],
            autonomy_mode=state["autonomy_mode"],
        )
        if not self.llm.supports_native_tools:
            sys_prompt += DEV_TEXT_FALLBACK_SUFFIX.format(
                tool_names=", ".join(sorted(DEV_TOOL_NAMES))
            )
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"Build / develop goal: {state['goal']}"},
        ]
        messages.extend(state.get("history", [])[-16:])

        tools_schema = self.tool_registry.to_openai_tools(allowed_names=DEV_TOOL_NAMES)
        try:
            resp = await self.llm.generate_with_tools(
                messages,
                tools=tools_schema if self.llm.supports_native_tools else None,
                temperature=self.temperature,
            )
        except LLMProviderError as exc:
            errors = list(state.get("errors", [])) + [str(exc)]
            now = utc_now_iso()
            await self.db.update_dev_run(
                state["run_id"],
                status="failed",
                phase="failed",
                errors=errors,
                state_snapshot=_snapshot_state(state),
                summary=f"LLM provider error: {exc}",
                completed_at=now,
            )
            if state.get("task_id"):
                await self.db.update_task(
                    state["task_id"],
                    status=TaskStatus.FAILED,
                    error=str(exc),
                    completed_at=now,
                )
            return {"action": "end", "status": "failed", "errors": errors, "summary": str(exc)}

        if self._is_cancelled(state):
            return await self._mark_cancelled(state)

        plan = state.get("plan", [])
        phase = state.get("phase", "planning")

        if resp.tool_calls:
            tc: LLMToolCall = resp.tool_calls[0]
            return {
                "action": "call_tool",
                "phase": phase,
                "plan": plan,
                "pending_tool_name": tc.name,
                "pending_tool_args": tc.arguments,
                "pending_tool_reason": f"Dev step {step_count + 1}: {tc.name}",
                "resume_pending": False,
            }

        decision = parse_supervisor_json(resp.content)
        if isinstance(decision.get("plan"), list) and decision["plan"]:
            plan = [str(x) for x in decision["plan"]][:12]
        if decision.get("phase"):
            phase = str(decision["phase"])

        if decision.get("action") == "call_tool" and decision.get("tool_name"):
            return {
                "action": "call_tool",
                "phase": phase,
                "plan": plan,
                "pending_tool_name": str(decision["tool_name"]),
                "pending_tool_args": decision.get("arguments") or {},
                "pending_tool_reason": str(decision.get("reason") or f"Dev step {step_count + 1}"),
                "resume_pending": False,
            }

        reply = str(decision.get("reply") or resp.content).strip()
        ts = state.get("test_results") or {}
        tests_passed = bool(ts.get("all_passed")) and not state.get("tests_stale", False)
        retries = state.get("correction_retries", 0)
        if (
            not tests_passed
            and retries < 2
            and decision.get("action") != "respond"
            and "?" not in reply
        ):
            history = list(state.get("history", []))
            if reply:
                history.append({"role": "assistant", "content": reply[:500]})
            history.append(
                {
                    "role": "user",
                    "content": "Tests have not passed yet. Do not stop with plain text — call the next workspace tool (`workspace_write_file`, `workspace_run_pytest`, etc.) now.",
                }
            )
            return {
                "action": "retry_plan",
                "phase": phase,
                "plan": plan,
                "history": history,
                "correction_retries": retries + 1,
                "step_count": step_count + 1,
            }

        return {
            "action": "finalize",
            "phase": "completed",
            "plan": plan,
            "summary": reply,
            "status": "completed",
        }

    def _route_after_plan(self, state: DevState) -> str:
        act = state.get("action")
        if act == "call_tool":
            return "exec_step"
        if act == "retry_plan":
            return "retry_plan"
        if act == "finalize":
            return "finalize"
        return "end"

    async def _node_exec_step(self, state: DevState) -> DevState:
        if self._is_cancelled(state):
            return await self._mark_cancelled(state)

        tool_name = state.get("pending_tool_name") or ""
        raw_args = dict(state.get("pending_tool_args") or {})
        if tool_name in DEV_TOOL_NAMES and "project_name" not in raw_args:
            raw_args["project_name"] = state["project_name"]

        step_count = state.get("step_count", 0) + 1
        debug_attempts = state.get("debug_attempts", 0)
        correction_retries = state.get("correction_retries", 0)
        files_modified = list(state.get("files_modified", []))
        commands_executed = list(state.get("commands_executed", []))
        errors = list(state.get("errors", []))
        history = list(state.get("history", []))
        test_results = state.get("test_results")
        tests_stale = bool(state.get("tests_stale", False))
        app_verified = bool(state.get("app_verified", False))
        requires_app = bool(state.get("requires_app_verification", False))
        phase = state.get("phase", "coding")

        if tool_name not in DEV_TOOL_NAMES:
            err_msg = f"Tool '{tool_name}' is not permitted in DevAgent; choose from DEV_TOOL_NAMES."
            history.append({"role": "user", "content": err_msg})
            return {
                "step_count": step_count,
                "correction_retries": correction_retries + 1,
                "history": history,
                "errors": errors + [err_msg],
                "resume_pending": False,
                "status": "failed" if correction_retries >= 2 else "running",
            }

        approval_obj = self._initial_approvals.pop(state["run_id"], None)

        try:
            wrapped_output = await self.tool_registry.execute(
                tool_name=tool_name,
                raw_arguments=raw_args,
                actor=state["actor"],
                task_id=state.get("task_id") or state["run_id"],
                conversation_id=state["conversation_id"],
                approval=approval_obj,
                reason=state.get("pending_tool_reason"),
            )
            correction_retries = 0
            inner = wrapped_output
            lines = wrapped_output.splitlines()
            if len(lines) >= 3 and lines[0].startswith("[BEGIN UNTRUSTED TOOL OUTPUT"):
                inner = "\n".join(lines[1:-1])

            parsed_out: Dict[str, Any] = {}
            try:
                parsed_out = json.loads(inner)
            except Exception:
                parsed_out = {}

            if tool_name in _FILE_MUTATION_TOOLS:
                phase = "coding"
                tests_stale = True
                app_verified = False
                p = parsed_out.get("path") or parsed_out.get("new_path") or raw_args.get("path")
                if p and p not in files_modified:
                    files_modified.append(str(p))
                requires_app = detect_requires_app_verification(
                    state["goal"], Path(state["project_root"])
                )

            if tool_name in _CMD_RECORD_TOOLS:
                exit_code = parsed_out.get("exit_code")
                if exit_code is None and tool_name == "workspace_verify_app":
                    exit_code = 0 if parsed_out.get("started_ok") else 1
                commands_executed.append(
                    {
                        "tool": tool_name,
                        "command": parsed_out.get("command") or [tool_name],
                        "exit_code": int(exit_code) if exit_code is not None else -1,
                        "timed_out": bool(parsed_out.get("timed_out", False)),
                        "elapsed_ms": parsed_out.get("elapsed_ms"),
                    }
                )

            if tool_name == "workspace_run_pytest":
                phase = "testing"
                ts = parsed_out.get("test_summary") or {}
                test_results = ts
                tests_stale = False
                if not ts.get("all_passed"):
                    phase = "debugging"
                    debug_attempts += 1
                    err_txt = (parsed_out.get("stdout") or "") + "\n" + (parsed_out.get("stderr") or "")
                    errors.append(f"pytest failed (attempt {debug_attempts}): {err_txt[-500:]}")

            if tool_name == "workspace_verify_app":
                phase = "verifying"
                app_verified = bool(parsed_out.get("started_ok"))
                if not app_verified:
                    debug_attempts += 1
                    errors.append(
                        f"App startup verification failed: {parsed_out.get('stderr', '')[-400:]}"
                    )

            history.append(
                {
                    "role": "assistant",
                    "content": f"Executed `{tool_name}` with {json.dumps(raw_args)}:\n{wrapped_output[:5000]}",
                }
            )
            all_passed_fresh = bool((test_results or {}).get("all_passed")) and not tests_stale
            next_hint = (
                "Tests pass! Run `workspace_verify_app` if not yet verified, or output your final verified summary."
                if all_passed_fresh
                else "Inspect the verified output above and execute the next workspace tool (`workspace_write_file`, `workspace_patch_file`, `workspace_run_pytest`, or `workspace_verify_app`) to continue building and testing."
            )
            history.append({"role": "user", "content": next_hint})

            progress = min(
                92,
                15 + int((step_count / max(1, state.get("max_steps", self.max_steps))) * 75),
            )
            new_state: DevState = {
                **state,
                "step_count": step_count,
                "debug_attempts": debug_attempts,
                "correction_retries": correction_retries,
                "phase": phase,
                "files_modified": files_modified,
                "commands_executed": commands_executed,
                "test_results": test_results,
                "tests_stale": tests_stale,
                "app_verified": app_verified,
                "requires_app_verification": requires_app,
                "errors": errors,
                "history": history,
                "pending_tool_name": None,
                "pending_tool_args": {},
                "pending_tool_reason": None,
                "resume_pending": False,
            }
            await self.db.update_dev_run(
                state["run_id"],
                status="running",
                phase=phase,
                progress=progress,
                plan=state.get("plan", []),
                files_modified=files_modified,
                commands_executed=commands_executed,
                test_results=test_results,
                app_verified=app_verified,
                requires_app_verification=requires_app,
                state_snapshot=_snapshot_state(new_state),
                errors=errors,
                debug_attempts=debug_attempts,
            )
            if state.get("task_id"):
                await self.db.update_task(
                    state["task_id"],
                    status=TaskStatus.EXECUTING,
                    progress=progress,
                    plan=state.get("plan", []),
                )

            next_status = "running"
            if debug_attempts > state.get("max_debug_iterations", self.max_debug_iterations):
                next_status = "debug_budget_exhausted"

            return {**new_state, "status": next_status}

        except ApprovalRequiredError as exc:
            paused_state: DevState = {
                **state,
                "step_count": step_count - 1,
                "debug_attempts": debug_attempts,
                "phase": "waiting_for_approval",
                "files_modified": files_modified,
                "commands_executed": commands_executed,
                "test_results": test_results,
                "tests_stale": tests_stale,
                "app_verified": app_verified,
                "requires_app_verification": requires_app,
                "errors": errors,
                "history": history,
                "pending_tool_name": tool_name,
                "pending_tool_args": raw_args,
                "pending_tool_reason": state.get("pending_tool_reason"),
            }
            progress = min(
                90,
                15 + int((max(0, step_count - 1) / max(1, state.get("max_steps", self.max_steps))) * 75),
            )
            await self.db.update_dev_run(
                state["run_id"],
                status="waiting_for_approval",
                phase="waiting_for_approval",
                progress=progress,
                files_modified=files_modified,
                commands_executed=commands_executed,
                test_results=test_results,
                app_verified=app_verified,
                requires_app_verification=requires_app,
                state_snapshot=_snapshot_state(paused_state),
                errors=errors,
                summary=exc.args[0],
            )
            if state.get("task_id"):
                await self.db.update_task(
                    state["task_id"],
                    status=TaskStatus.WAITING_FOR_APPROVAL,
                    progress=progress,
                    approval_id=exc.approval_id,
                    plan=state.get("plan", []),
                )
            return {
                "step_count": step_count - 1,
                "status": "waiting_for_approval",
                "summary": exc.args[0],
                "resume_pending": False,
            }
        except (ToolExecutionError, SecurityViolationError) as exc:
            err_msg = f"{tool_name} failed: {exc}"
            errors.append(err_msg)
            if tool_name in _CMD_RECORD_TOOLS:
                commands_executed.append(
                    {
                        "tool": tool_name,
                        "command": [tool_name],
                        "exit_code": -1,
                        "timed_out": False,
                        "error": str(exc)[:300],
                    }
                )
            history.append(
                {
                    "role": "user",
                    "content": f"Correction needed — {err_msg}. Fix arguments or approach and retry.",
                }
            )
            await self.db.update_dev_run(
                state["run_id"],
                errors=errors,
                files_modified=files_modified,
                commands_executed=commands_executed,
                state_snapshot=_snapshot_state({**state, "errors": errors, "history": history}),
            )
            return {
                "step_count": step_count,
                "correction_retries": correction_retries + 1,
                "errors": errors,
                "commands_executed": commands_executed,
                "history": history,
                "pending_tool_name": None,
                "resume_pending": False,
                "status": "failed" if correction_retries >= 2 else "running",
                "summary": err_msg,
            }

    def _route_after_exec(self, state: DevState) -> str:
        st = state.get("status", "running")
        if st in ("waiting_for_approval", "cancelled"):
            return "end"
        if st in ("budget_exhausted", "debug_budget_exhausted", "failed"):
            return "finalize"
        if state.get("step_count", 0) >= state.get("max_steps", self.max_steps):
            return "finalize"
        return "plan_step"

    async def _node_finalize(self, state: DevState) -> DevState:
        if self._is_cancelled(state) or state.get("status") == "cancelled":
            return await self._mark_cancelled(state)

        raw_status = state.get("status", "completed")
        requires_app = bool(state.get("requires_app_verification")) or detect_requires_app_verification(
            state["goal"], Path(state["project_root"])
        )
        ts = state.get("test_results") or {}
        tests_stale = bool(state.get("tests_stale", False))
        tests_passed = (
            bool(ts.get("all_passed"))
            and int(ts.get("passed", 0)) >= 1
            and int(ts.get("failed", 0)) == 0
            and int(ts.get("errors", 0)) == 0
            and not tests_stale
        )
        app_verified = bool(state.get("app_verified", False))
        startup_ok = (not requires_app) or app_verified

        errors = list(state.get("errors", []))
        if tests_stale:
            errors.append("Code was modified after the last pytest run; tests must re-run.")
        if requires_app and not app_verified:
            errors.append("Application startup verification (workspace_verify_app) did not pass after last modification.")

        if (
            raw_status in ("budget_exhausted", "debug_budget_exhausted", "failed")
            or not tests_passed
            or not startup_ok
        ):
            final_status = "failed"
        else:
            final_status = "completed"

        verified_facts = (
            f"Verified Status: {final_status} | "
            f"Files Modified ({len(state.get('files_modified', []))}): {state.get('files_modified', [])} | "
            f"Commands ({len(state.get('commands_executed', []))}) | "
            f"Tests: {json.dumps(ts) if ts else 'not passed'} (stale={tests_stale}) | "
            f"App Startup Verified: {app_verified} (required={requires_app})."
        )
        model_narrative = (state.get("summary") or "").strip()
        summary = (
            f"{model_narrative}\n\n{verified_facts}"
            if (model_narrative and final_status == "completed")
            else verified_facts
        )
        now = utc_now_iso()

        await self.db.update_dev_run(
            state["run_id"],
            status=final_status,
            phase=final_status,
            progress=100,
            plan=state.get("plan", []),
            files_modified=state.get("files_modified", []),
            commands_executed=state.get("commands_executed", []),
            test_results=state.get("test_results"),
            app_verified=app_verified,
            requires_app_verification=requires_app,
            state_snapshot=_snapshot_state(state),
            errors=errors,
            debug_attempts=state.get("debug_attempts", 0),
            summary=summary,
            completed_at=now,
        )
        if state.get("task_id"):
            await self.db.update_task(
                state["task_id"],
                status=TaskStatus.COMPLETED if final_status == "completed" else TaskStatus.FAILED,
                progress=100,
                result={
                    "summary": summary,
                    "test_results": ts,
                    "app_verified": app_verified,
                    "files_modified": state.get("files_modified", []),
                },
                error=None if final_status == "completed" else summary,
                completed_at=now,
            )
        return {"status": final_status, "summary": summary}

    async def run(
        self,
        *,
        project_name: str,
        goal: str,
        actor: str,
        conversation_id: str,
        task_id: Optional[str] = None,
        max_steps: Optional[int] = None,
        existing_run_id: Optional[str] = None,
        resume_state: Optional[Dict[str, Any]] = None,
        initial_approval: Optional[ApprovalRecord] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> DevRunRecord:
        proj, proj_root = await self.workspace.resolve_project(project_name)
        requires_app = detect_requires_app_verification(goal, proj_root)

        if existing_run_id:
            run_id = existing_run_id
            await self.db.update_dev_run(
                run_id,
                status="running",
                phase="resuming" if resume_state else "planning",
                requires_app_verification=requires_app,
            )
        else:
            run_rec = await self.db.create_dev_run(
                project_id=proj.id,
                goal=goal,
                task_id=task_id,
                status="running",
                phase="planning",
                requires_app_verification=requires_app,
            )
            run_id = run_rec.id

        ev = cancel_event or asyncio.Event()
        self._cancel_events[run_id] = ev
        if initial_approval is not None:
            self._initial_approvals[run_id] = initial_approval

        snap = resume_state or {}
        initial: DevState = {
            "run_id": run_id,
            "project_id": proj.id,
            "project_name": proj.name,
            "project_root": str(proj_root),
            "autonomy_mode": proj.autonomy_mode,
            "task_id": snap.get("task_id", task_id),
            "conversation_id": snap.get("conversation_id", conversation_id),
            "actor": snap.get("actor", actor),
            "goal": snap.get("goal", goal),
            "max_steps": max_steps or snap.get("max_steps") or self.max_steps,
            "max_debug_iterations": snap.get("max_debug_iterations") or self.max_debug_iterations,
            "step_count": int(snap.get("step_count", 0)),
            "debug_attempts": int(snap.get("debug_attempts", 0)),
            "correction_retries": int(snap.get("correction_retries", 0)),
            "phase": snap.get("phase", "planning"),
            "plan": list(snap.get("plan", [])),
            "history": list(snap.get("history", [])),
            "files_modified": list(snap.get("files_modified", [])),
            "commands_executed": list(snap.get("commands_executed", [])),
            "test_results": snap.get("test_results"),
            "tests_stale": bool(snap.get("tests_stale", False)),
            "app_verified": bool(snap.get("app_verified", False)),
            "requires_app_verification": requires_app or bool(snap.get("requires_app_verification", False)),
            "errors": list(snap.get("errors", [])),
            "pending_tool_name": snap.get("pending_tool_name"),
            "pending_tool_args": dict(snap.get("pending_tool_args") or {}),
            "pending_tool_reason": snap.get("pending_tool_reason"),
            "resume_pending": bool(initial_approval is not None and snap.get("pending_tool_name")),
            "status": "running",
        }

        try:
            await self._graph.ainvoke(
                initial,
                config={"recursion_limit": max(60, (max_steps or self.max_steps) * 3)},
            )
        except asyncio.CancelledError:
            await self._mark_cancelled(initial)
            raise
        except Exception as exc:
            now = utc_now_iso()
            errs = list(initial.get("errors", [])) + [f"Unhandled DevAgent error ({type(exc).__name__}): {exc}"]
            await self.db.update_dev_run(
                run_id,
                status="failed",
                phase="failed",
                errors=errs,
                summary=errs[-1],
                completed_at=now,
            )
            if initial.get("task_id"):
                await self.db.update_task(
                    initial["task_id"],
                    status=TaskStatus.FAILED,
                    error=errs[-1],
                    completed_at=now,
                )
        finally:
            self._cancel_events.pop(run_id, None)
            self._initial_approvals.pop(run_id, None)

        updated = await self.db.get_dev_run(run_id)
        assert updated is not None
        return updated
