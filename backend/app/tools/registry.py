from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Type

from pydantic import BaseModel, ValidationError

from app.core.exceptions import (
    ApprovalRequiredError,
    SecurityViolationError,
    ToolExecutionError,
)
from app.database.sqlite import SQLiteDatabase
from app.models.schemas import ApprovalRecord, PermissionLevel, ToolSpec
from app.security.audit import AuditLogger
from app.security.policy import SecurityPolicy, compute_action_hash
from app.security.validation import wrap_untrusted_output

ToolHandler = Callable[[BaseModel], Awaitable[Any]]


@dataclass
class RegisteredTool:
    name: str
    description: str
    input_model: Type[BaseModel]
    permission_level: PermissionLevel
    timeout_seconds: int
    handler: ToolHandler
    autonomy_category: str = "standard"  # "read" | "workspace_edit" | "workspace_test" | "sensitive" | "standard"

    def to_spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            permission_level=self.permission_level,
            timeout_seconds=self.timeout_seconds,
            parameters_schema=self.input_model.model_json_schema(),
        )

    def to_openai_tool(self) -> Dict[str, Any]:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


class ToolRegistry:
    """Centralized, policy-enforced registry for all JARVIS tools."""

    def __init__(
        self,
        db: SQLiteDatabase,
        policy: SecurityPolicy,
        audit: AuditLogger,
        workspace_manager: Optional[Any] = None,
        isolation_manager: Optional[Any] = None,
    ) -> None:
        self.db = db
        self.policy = policy
        self.audit = audit
        self.workspace_manager = workspace_manager
        self.isolation_manager = isolation_manager
        self._tools: Dict[str, RegisteredTool] = {}

    def register(self, tool: RegisteredTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[RegisteredTool]:
        return self._tools.get(name)

    def list_specs(self) -> List[ToolSpec]:
        return [t.to_spec() for t in self._tools.values()]

    def to_openai_tools(self, allowed_names: Optional[set[str]] = None) -> List[Dict[str, Any]]:
        tools: List[Dict[str, Any]] = []
        for t in self._tools.values():
            if t.permission_level == PermissionLevel.RESTRICTED:
                continue
            if allowed_names is not None and t.name not in allowed_names:
                continue
            tools.append(t.to_openai_tool())
        return tools

    def format_tools_for_prompt(self, allowed_names: Optional[set[str]] = None) -> str:
        lines: List[str] = []
        for t in self._tools.values():
            if t.permission_level == PermissionLevel.RESTRICTED:
                continue
            if allowed_names is not None and t.name not in allowed_names:
                continue
            schema_props = t.input_model.model_json_schema().get("properties", {})
            params = ", ".join(
                f"{k}: {v.get('type', 'any')}" for k, v in schema_props.items()
            )
            lines.append(
                f"- {t.name}({params}) [Level {int(t.permission_level)}]: {t.description}"
            )
        return "\n".join(lines)

    async def execute(
        self,
        *,
        tool_name: str,
        raw_arguments: Dict[str, Any],
        actor: str,
        task_id: str,
        conversation_id: str,
        approval: Optional[ApprovalRecord] = None,
        reason: Optional[str] = None,
        approval_context: Optional[Dict[str, Any]] = None,
        execution_idempotency_key: Optional[str] = None,
    ) -> str:
        tool = self._tools.get(tool_name)
        if not tool:
            await self.audit.log(
                actor=actor,
                action="tool_execute",
                tool_name=tool_name,
                parameters=raw_arguments,
                decision="denied",
                outcome="unknown_tool",
                details=f"Tool '{tool_name}' is not registered.",
            )
            raise SecurityViolationError(f"Tool '{tool_name}' is not registered.")

        # Validate input arguments against Pydantic schema
        try:
            validated_args = tool.input_model.model_validate(raw_arguments or {})
        except ValidationError as exc:
            await self.audit.log(
                actor=actor,
                action="tool_execute",
                tool_name=tool_name,
                permission_level=int(tool.permission_level),
                parameters=raw_arguments,
                decision="denied",
                outcome="invalid_arguments",
                details=str(exc),
            )
            raise ToolExecutionError(f"Invalid arguments for {tool_name}: {exc}") from exc

        canonical_args = validated_args.model_dump()
        action_hash = compute_action_hash(tool_name, canonical_args)

        project_authorized = False
        if (
            self.workspace_manager is not None
            and tool.autonomy_category in ("workspace_edit", "workspace_test")
            and isinstance(canonical_args.get("project_name"), str)
            and canonical_args["project_name"].strip()
        ):
            try:
                proj, _ = await self.workspace_manager.resolve_project(
                    canonical_args["project_name"]
                )
                project_authorized = proj.autonomy_mode == "authorized_workspace"
            except Exception:
                project_authorized = False

        autonomous_execution_allowed = False
        isolation_limitation = ""
        if self.isolation_manager is not None:
            cap = self.isolation_manager.probe_capability()
            autonomous_execution_allowed = bool(cap.autonomous_execution_allowed)
            isolation_limitation = cap.limitation or ""

        decision = self.policy.evaluate(
            tool.permission_level,
            autonomy_category=tool.autonomy_category,
            project_authorized=project_authorized,
            autonomous_execution_allowed=autonomous_execution_allowed,
        )

        if decision == "deny":
            await self.audit.log(
                actor=actor,
                action="tool_execute",
                tool_name=tool_name,
                permission_level=int(tool.permission_level),
                parameters=canonical_args,
                action_hash=action_hash,
                decision="denied",
                outcome="restricted_blocked",
                details="Level 3 restricted action is permanently blocked.",
            )
            raise SecurityViolationError(
                f"Action '{tool_name}' is Level 3 (RESTRICTED) and cannot be executed."
            )

        tracked_idem_key: Optional[str] = None
        if decision == "require_approval":
            context_payload: Dict[str, Any] = {
                "task_id": task_id,
                "conversation_id": conversation_id,
                **(approval_context or {}),
            }
            if approval is None:
                default_reason = (
                    f"Host lacks container/VM execution isolation ({isolation_limitation or 'isolation disabled'}); human approval is required for '{tool_name}'."
                    if tool.autonomy_category == "workspace_test" and not autonomous_execution_allowed
                    else f"Tool '{tool_name}' requires human approval (Level 2)."
                )
                approval_reason = (reason or "").strip()
                if tool.autonomy_category == "workspace_test" and not autonomous_execution_allowed:
                    approval_reason = f"{approval_reason} — {default_reason}".strip(" —") if approval_reason else default_reason
                elif not approval_reason:
                    approval_reason = default_reason
                pending = await self.db.create_approval(
                    task_id=task_id,
                    conversation_id=conversation_id,
                    tool_name=tool_name,
                    arguments=canonical_args,
                    action_hash=action_hash,
                    reason=approval_reason,
                    context=context_payload,
                    execution_idempotency_key=execution_idempotency_key,
                )
                await self.audit.log(
                    actor=actor,
                    action="tool_execute",
                    tool_name=tool_name,
                    permission_level=int(tool.permission_level),
                    parameters=canonical_args,
                    action_hash=action_hash,
                    decision="approval_required",
                    outcome="paused",
                    details=f"Created approval request {pending.id}",
                )
                raise ApprovalRequiredError(
                    approval_id=pending.id,
                    tool_name=tool_name,
                    message=f"Approval required for '{tool_name}' (approval_id={pending.id}).",
                )
            # Verify existing approval matches exact tool, parameters, and execution context
            self.policy.verify_approval(approval, tool_name, canonical_args)
            if approval.context.get("task_id") and approval.context["task_id"] != task_id:
                raise SecurityViolationError(
                    f"Approval '{approval.id}' task context mismatch (expected {approval.context.get('task_id')}, got {task_id})."
                )
            if (
                approval.context.get("conversation_id")
                and approval.context["conversation_id"] != conversation_id
            ):
                raise SecurityViolationError(
                    f"Approval '{approval.id}' conversation context mismatch."
                )
            tracked_idem_key = (
                execution_idempotency_key
                or approval.execution_idempotency_key
                or f"approval:{approval.id}:{action_hash}"
            )
        elif execution_idempotency_key:
            tracked_idem_key = execution_idempotency_key

        if tracked_idem_key:
            acquired, existing_exec = await self.db.try_acquire_tool_execution(
                idempotency_key=tracked_idem_key,
                task_id=task_id,
                approval_id=approval.id if approval else None,
                tool_name=tool_name,
                action_hash=action_hash,
            )
            if not acquired:
                if (
                    approval is None
                    and existing_exec is not None
                    and existing_exec.status == "completed"
                    and existing_exec.result is not None
                ):
                    await self.audit.log(
                        actor=actor,
                        action="tool_execute",
                        tool_name=tool_name,
                        permission_level=int(tool.permission_level),
                        parameters=canonical_args,
                        action_hash=action_hash,
                        decision="allowed_cached_idempotent",
                        outcome="deduplicated",
                        details=f"Returned idempotent cached result for {tracked_idem_key}.",
                    )
                    return wrap_untrusted_output(tool_name, str(existing_exec.result))
                await self.audit.log(
                    actor=actor,
                    action="tool_execute",
                    tool_name=tool_name,
                    permission_level=int(tool.permission_level),
                    parameters=canonical_args,
                    action_hash=action_hash,
                    decision="denied",
                    outcome="duplicate_side_effect_blocked",
                    details=(
                        f"Blocked duplicate tool execution for idempotency_key={tracked_idem_key} "
                        f"(existing status={existing_exec.status if existing_exec else 'unknown'})."
                    ),
                )
                raise SecurityViolationError(
                    f"Duplicate execution blocked for '{tool_name}' (idempotency_key={tracked_idem_key})."
                )

        # Execute tool with timeout
        try:
            raw_result = await asyncio.wait_for(
                tool.handler(validated_args),
                timeout=tool.timeout_seconds,
            )
            result_str = str(raw_result)
            if tracked_idem_key:
                await self.db.complete_tool_execution(
                    tracked_idem_key, status="completed", result=result_str
                )
            await self.audit.log(
                actor=actor,
                action="tool_execute",
                tool_name=tool_name,
                permission_level=int(tool.permission_level),
                parameters=canonical_args,
                action_hash=action_hash,
                decision="allowed_autonomous" if decision == "allow_autonomous" else "allowed",
                outcome="success",
            )
            return wrap_untrusted_output(tool_name, result_str)
        except asyncio.TimeoutError as exc:
            if tracked_idem_key:
                await self.db.complete_tool_execution(
                    tracked_idem_key,
                    status="failed",
                    error=f"Timed out after {tool.timeout_seconds}s.",
                )
            await self.audit.log(
                actor=actor,
                action="tool_execute",
                tool_name=tool_name,
                permission_level=int(tool.permission_level),
                parameters=canonical_args,
                action_hash=action_hash,
                decision="allowed",
                outcome="timeout",
                details=f"Exceeded {tool.timeout_seconds}s timeout",
            )
            raise ToolExecutionError(
                f"Tool '{tool_name}' timed out after {tool.timeout_seconds}s."
            ) from exc
        except Exception as exc:
            if tracked_idem_key:
                await self.db.complete_tool_execution(
                    tracked_idem_key, status="failed", error=str(exc)
                )
            raise
        except SecurityViolationError:
            await self.audit.log(
                actor=actor,
                action="tool_execute",
                tool_name=tool_name,
                permission_level=int(tool.permission_level),
                parameters=canonical_args,
                action_hash=action_hash,
                decision="denied",
                outcome="security_violation",
            )
            raise
        except Exception as exc:
            await self.audit.log(
                actor=actor,
                action="tool_execute",
                tool_name=tool_name,
                permission_level=int(tool.permission_level),
                parameters=canonical_args,
                action_hash=action_hash,
                decision="allowed",
                outcome="error",
                details=str(exc),
            )
            raise ToolExecutionError(f"Tool '{tool_name}' failed: {exc}") from exc
