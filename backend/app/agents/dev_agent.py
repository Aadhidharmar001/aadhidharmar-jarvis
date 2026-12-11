from __future__ import annotations

import json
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
from app.models.schemas import DevRunRecord, TaskStatus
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
3. Before finishing any build, you MUST run `workspace_run_pytest` and (for servers/APIs) `workspace_verify_app` to prove the application starts and all tests pass.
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
    app_verified: bool
    errors: List[str]
    pending_tool_name: Optional[str]
    pending_tool_args: Dict[str, Any]
    pending_tool_reason: Optional[str]
    action: str
    status: str
    summary: str


class DevAgent:
    """LangGraph autonomous software engineering agent inside an authorized workspace."""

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
        self._graph = self._build_graph()

    def _build_graph(self):
        g = StateGraph(DevState)
        g.add_node("plan_step", self._node_plan_step)
        g.add_node("exec_step", self._node_exec_step)
        g.add_node("finalize", self._node_finalize)

        g.add_edge(START, "plan_step")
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

    async def _node_plan_step(self, state: DevState) -> DevState:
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
            await self.db.update_dev_run(
                state["run_id"],
                status="failed",
                phase="failed",
                errors=errors,
                summary=f"LLM provider error: {exc}",
                completed_at=utc_now_iso(),
            )
            return {"action": "end", "status": "failed", "errors": errors, "summary": str(exc)}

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
            }

        reply = str(decision.get("reply") or resp.content).strip()
        tests_passed = bool((state.get("test_results") or {}).get("all_passed"))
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
        app_verified = state.get("app_verified", False)
        phase = state.get("phase", "coding")

        if tool_name not in DEV_TOOL_NAMES:
            err_msg = f"Tool '{tool_name}' is not permitted in DevAgent; choose from DEV_TOOL_NAMES."
            history.append({"role": "user", "content": err_msg})
            return {
                "step_count": step_count,
                "correction_retries": correction_retries + 1,
                "history": history,
                "errors": errors + [err_msg],
                "status": "failed" if correction_retries >= 2 else "running",
            }

        try:
            wrapped_output = await self.tool_registry.execute(
                tool_name=tool_name,
                raw_arguments=raw_args,
                actor=state["actor"],
                task_id=state.get("task_id") or state["run_id"],
                conversation_id=state["conversation_id"],
                reason=state.get("pending_tool_reason"),
            )
            correction_retries = 0
            # Parse inner JSON result for real state tracking
            inner = wrapped_output
            lines = wrapped_output.splitlines()
            if len(lines) >= 3 and lines[0].startswith("[BEGIN UNTRUSTED TOOL OUTPUT"):
                inner = "\n".join(lines[1:-1])

            parsed_out: Dict[str, Any] = {}
            try:
                parsed_out = json.loads(inner)
            except Exception:
                parsed_out = {}

            if tool_name in ("workspace_write_file", "workspace_patch_file", "workspace_rename_file"):
                phase = "coding"
                p = parsed_out.get("path") or parsed_out.get("new_path") or raw_args.get("path")
                if p and p not in files_modified:
                    files_modified.append(str(p))

            if tool_name in (
                "workspace_run_pytest",
                "workspace_run_ruff",
                "workspace_run_python",
                "workspace_verify_app",
                "workspace_git_local",
                "workspace_run_node",
            ):
                commands_executed.append(
                    {
                        "tool": tool_name,
                        "command": parsed_out.get("command") or [tool_name],
                        "exit_code": parsed_out.get("exit_code", 0 if parsed_out.get("started_ok") else 1),
                        "timed_out": parsed_out.get("timed_out", False),
                    }
                )

            if tool_name == "workspace_run_pytest":
                phase = "testing"
                ts = parsed_out.get("test_summary") or {}
                test_results = ts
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
            next_hint = (
                "Tests pass! Run `workspace_verify_app` if not yet verified, or output your final verified summary."
                if (test_results or {}).get("all_passed")
                else "Inspect the verified output above and execute the next workspace tool (`workspace_write_file`, `workspace_patch_file`, `workspace_run_pytest`, or `workspace_verify_app`) to continue building and testing."
            )
            history.append(
                {
                    "role": "user",
                    "content": next_hint,
                }
            )

            await self.db.update_dev_run(
                state["run_id"],
                phase=phase,
                plan=state.get("plan", []),
                files_modified=files_modified,
                commands_executed=commands_executed,
                test_results=test_results,
                errors=errors,
                debug_attempts=debug_attempts,
            )
            if state.get("task_id"):
                progress = min(92, 15 + int((step_count / max(1, state.get("max_steps", self.max_steps))) * 75))
                await self.db.update_task(
                    state["task_id"],
                    status=TaskStatus.EXECUTING,
                    progress=progress,
                    plan=state.get("plan", []),
                )

            next_status = "running"
            if debug_attempts > state.get("max_debug_iterations", self.max_debug_iterations):
                next_status = "debug_budget_exhausted"

            return {
                "step_count": step_count,
                "debug_attempts": debug_attempts,
                "correction_retries": correction_retries,
                "phase": phase,
                "files_modified": files_modified,
                "commands_executed": commands_executed,
                "test_results": test_results,
                "app_verified": app_verified,
                "errors": errors,
                "history": history,
                "status": next_status,
            }

        except ApprovalRequiredError as exc:
            await self.db.update_dev_run(
                state["run_id"],
                status="waiting_for_approval",
                phase="waiting_for_approval",
                files_modified=files_modified,
                commands_executed=commands_executed,
                errors=errors,
                summary=exc.args[0],
            )
            return {
                "step_count": step_count,
                "status": "waiting_for_approval",
                "summary": exc.args[0],
            }
        except (ToolExecutionError, SecurityViolationError) as exc:
            err_msg = f"{tool_name} failed: {exc}"
            errors.append(err_msg)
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
            )
            return {
                "step_count": step_count,
                "correction_retries": correction_retries + 1,
                "errors": errors,
                "history": history,
                "status": "failed" if correction_retries >= 2 else "running",
                "summary": err_msg,
            }

    def _route_after_exec(self, state: DevState) -> str:
        st = state.get("status", "running")
        if st == "waiting_for_approval":
            return "end"
        if st in ("budget_exhausted", "debug_budget_exhausted", "failed"):
            return "finalize"
        if state.get("step_count", 0) >= state.get("max_steps", self.max_steps):
            return "finalize"
        return "plan_step"

    async def _node_finalize(self, state: DevState) -> DevState:
        ts = state.get("test_results") or {}
        tests_passed = bool(ts.get("all_passed"))
        raw_status = state.get("status", "completed")
        if raw_status in ("budget_exhausted", "debug_budget_exhausted", "failed") or not tests_passed:
            final_status = "failed"
        else:
            final_status = "completed"

        summary = state.get("summary") or ""
        if not summary or final_status == "failed":
            summary = (
                f"Project '{state['project_name']}' run finished ({final_status}). "
                f"Files modified: {len(state.get('files_modified', []))}. "
                f"Commands executed: {len(state.get('commands_executed', []))}. "
                f"Tests: {json.dumps(ts) if ts else 'not passed'}. "
                f"App startup verified: {state.get('app_verified', False)}."
            )

        await self.db.update_dev_run(
            state["run_id"],
            status=final_status,
            phase=final_status,
            plan=state.get("plan", []),
            files_modified=state.get("files_modified", []),
            commands_executed=state.get("commands_executed", []),
            test_results=state.get("test_results"),
            errors=state.get("errors", []),
            debug_attempts=state.get("debug_attempts", 0),
            summary=summary,
            completed_at=utc_now_iso(),
        )
        if state.get("task_id"):
            await self.db.update_task(
                state["task_id"],
                status=TaskStatus.COMPLETED if final_status == "completed" else TaskStatus.FAILED,
                progress=100,
                result={"summary": summary, "test_results": ts},
                error=None if final_status == "completed" else summary,
                completed_at=utc_now_iso(),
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
    ) -> DevRunRecord:
        proj, proj_root = await self.workspace.resolve_project(project_name)
        run_rec = await self.db.create_dev_run(
            project_id=proj.id, goal=goal, task_id=task_id
        )
        initial: DevState = {
            "run_id": run_rec.id,
            "project_id": proj.id,
            "project_name": proj.name,
            "project_root": str(proj_root),
            "autonomy_mode": proj.autonomy_mode,
            "task_id": task_id,
            "conversation_id": conversation_id,
            "actor": actor,
            "goal": goal,
            "max_steps": max_steps or self.max_steps,
            "max_debug_iterations": self.max_debug_iterations,
            "step_count": 0,
            "debug_attempts": 0,
            "correction_retries": 0,
            "phase": "planning",
            "plan": [],
            "history": [],
            "files_modified": [],
            "commands_executed": [],
            "test_results": None,
            "app_verified": False,
            "errors": [],
            "status": "running",
        }
        await self._graph.ainvoke(initial, config={"recursion_limit": max(60, (max_steps or self.max_steps) * 3)})
        updated = await self.db.get_dev_run(run_rec.id)
        assert updated is not None
        return updated
