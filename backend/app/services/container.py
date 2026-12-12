from __future__ import annotations

import json
from typing import Dict, List, Optional

from fastapi import Request
from pydantic import BaseModel, Field

from app.agents.dev_agent import DevAgent
from app.agents.specialists import classify_request
from app.core.config import Settings
from app.database.sqlite import SQLiteDatabase
from app.execution.runner import ControlledCommandRunner
from app.memory.embeddings import EmbeddingService
from app.memory.extractor import auto_extract_and_store
from app.memory.rag import DocumentRAGService
from app.memory.store import MemoryStore
from app.models.schemas import PermissionLevel, TaskRecord, TaskStatus
from app.security.audit import AuditLogger
from app.security.policy import SecurityPolicy
from app.services.briefing import BriefingService
from app.services.dev_run_manager import DevRunManager, DuplicateDevRunError
from app.services.google_workspace import GoogleWorkspaceClient
from app.services.llm_provider import LLMProvider, build_llm_provider
from app.services.model_router import HybridModelRouter, RoutingDecision
from app.services.scheduler import ProactiveScheduler
from app.services.task_engine import TaskSubmissionResult, UniversalTaskEngine
from app.tools.assistant_tools import register_assistant_tools
from app.tools.browser_tools import register_browser_tools
from app.tools.builtin_tools import register_builtin_tools
from app.tools.desktop_tools import register_desktop_tools
from app.tools.dev_exec_tools import register_dev_exec_tools
from app.tools.rag_tools import register_rag_tools
from app.tools.registry import RegisteredTool, ToolRegistry
from app.tools.sandbox_tools import register_sandbox_tools
from app.tools.workspace_tools import register_workspace_tools
from app.workflows.jarvis_graph import JarvisWorkflow
from app.workspace.manager import WorkspaceManager


class _DevelopProjectToolInput(BaseModel):
    project_name: str = Field(..., min_length=1, max_length=64)
    goal: str = Field(..., min_length=4, max_length=3000)


class JarvisContainer:
    """Dependency container holding initialized JARVIS backend services."""

    def __init__(
        self,
        settings: Settings,
        db: SQLiteDatabase,
        llm_override: Optional[LLMProvider] = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.embedder = EmbeddingService(settings)
        self.memory_store = MemoryStore(db, embedder=self.embedder)
        self.rag_service = DocumentRAGService(
            db=db, settings=settings, embedder=self.embedder
        )
        self.google_client = GoogleWorkspaceClient(settings)
        self.briefing_service = BriefingService(
            db=db,
            memory_store=self.memory_store,
            google_client=self.google_client,
        )
        self.scheduler = ProactiveScheduler(
            db=db,
            briefing_service=self.briefing_service,
            rag_service=self.rag_service,
            interval_seconds=settings.scheduler_interval_seconds,
        )
        self.policy = SecurityPolicy()
        self.audit = AuditLogger(db)
        self.memory_store.audit = self.audit
        self.workspace_manager = WorkspaceManager(settings=settings, db=db)
        self.command_runner = ControlledCommandRunner(settings=settings)
        self.task_engine = UniversalTaskEngine(
            db=db,
            audit=self.audit,
            command_runner=self.command_runner,
        )
        self.model_router = HybridModelRouter(
            settings=settings, db=db, audit=self.audit
        )
        self.tool_registry = ToolRegistry(
            db=db,
            policy=self.policy,
            audit=self.audit,
            workspace_manager=self.workspace_manager,
            isolation_manager=self.command_runner.isolation,
        )
        self.dev_run_manager = DevRunManager(lambda: self)
        register_builtin_tools(self.tool_registry, settings, self.memory_store)
        register_sandbox_tools(self.tool_registry, settings)
        register_browser_tools(self.tool_registry, settings)
        register_desktop_tools(self.tool_registry, settings)
        register_rag_tools(
            self.tool_registry,
            self.rag_service,
            self.memory_store,
            timeout_seconds=settings.tool_execution_timeout_seconds,
        )
        register_assistant_tools(
            self.tool_registry,
            db=db,
            briefing_service=self.briefing_service,
            google_client=self.google_client,
            timeout_seconds=settings.tool_execution_timeout_seconds,
        )
        register_workspace_tools(
            self.tool_registry,
            self.workspace_manager,
            timeout_seconds=settings.tool_execution_timeout_seconds,
        )
        register_dev_exec_tools(
            self.tool_registry,
            self.workspace_manager,
            self.command_runner,
            timeout_seconds=settings.command_execution_timeout_seconds,
        )
        self._llm_override = llm_override
        self.runtime_provider: str = settings.llm_provider
        self.runtime_model: str = (
            settings.gemini_model
            if settings.llm_provider == "gemini"
            else settings.openai_model
            if settings.llm_provider == "openai"
            else settings.llm_model
        )
        self.runtime_temperature: float = settings.llm_temperature
        self.runtime_routing_mode: str = settings.model_routing_mode
        self.runtime_cloud_enabled: bool = settings.cloud_routing_enabled
        self.runtime_cloud_budget: int = settings.cloud_daily_token_budget

        async def _handle_develop_project(args: _DevelopProjectToolInput) -> str:
            existing = await self.db.get_workspace_project_by_name(args.project_name)
            if not existing:
                await self.workspace_manager.create_project(
                    name=args.project_name,
                    description=args.goal[:200],
                    autonomy_mode="authorized_workspace",
                    private_local_only=True,
                )
            try:
                run = await self.dev_run_manager.start_run(
                    project_id_or_name=args.project_name,
                    goal=args.goal,
                    actor="supervisor-tool",
                )
                return json.dumps(run.model_dump(), indent=2)
            except DuplicateDevRunError as exc:
                return json.dumps(
                    {
                        "conflict": True,
                        "message": str(exc),
                        "active_run": exc.active_run.model_dump(),
                    },
                    indent=2,
                )

        self.tool_registry.register(
            RegisteredTool(
                name="develop_project",
                description="Autonomously build, test, debug, and verify a complete software project inside WORKSPACE_ROOT.",
                input_model=_DevelopProjectToolInput,
                permission_level=PermissionLevel.AUTOMATIC,
                timeout_seconds=240,
                handler=_handle_develop_project,
                autonomy_category="standard",
            )
        )

    def get_llm(self) -> LLMProvider:
        if self._llm_override is not None:
            return self._llm_override
        return build_llm_provider(
            self.settings,
            provider_override=self.runtime_provider,
            model_override=self.runtime_model,
        )

    async def select_llm_for_task(
        self,
        *,
        task_complexity: str = "standard",
        private_local_only: bool = False,
        messages: Optional[List[Dict[str, str]]] = None,
    ) -> RoutingDecision:
        return await self.model_router.select_provider(
            runtime_provider=self.runtime_provider,
            runtime_model=self.runtime_model,
            routing_mode=self.runtime_routing_mode,
            cloud_enabled=self.runtime_cloud_enabled,
            daily_budget=self.runtime_cloud_budget,
            task_complexity=task_complexity,
            private_local_only=private_local_only,
            messages=messages,
            llm_override=self._llm_override,
        )

    def build_workflow(
        self,
        llm_override: Optional[LLMProvider] = None,
        *,
        routing_decision: Optional[RoutingDecision] = None,
        task_complexity: str = "standard",
        private_local_only: bool = False,
    ) -> JarvisWorkflow:
        return JarvisWorkflow(
            db=self.db,
            memory_store=self.memory_store,
            tool_registry=self.tool_registry,
            llm=llm_override or (routing_decision.llm if routing_decision else self.get_llm()),
            rag_service=self.rag_service,
            temperature=self.runtime_temperature,
            max_tool_calls=self.settings.max_tool_calls_per_turn,
            model_router=self.model_router,
            routing_decision=routing_decision,
            routing_context={
                "runtime_provider": self.runtime_provider,
                "runtime_model": self.runtime_model,
                "routing_mode": self.runtime_routing_mode,
                "cloud_enabled": self.runtime_cloud_enabled,
                "daily_budget": self.runtime_cloud_budget,
                "task_complexity": task_complexity,
                "private_local_only": private_local_only,
            },
        )

    def build_dev_agent(self, llm_override: Optional[LLMProvider] = None) -> DevAgent:
        return DevAgent(
            db=self.db,
            workspace=self.workspace_manager,
            tool_registry=self.tool_registry,
            llm=llm_override or self.get_llm(),
            temperature=min(0.2, self.runtime_temperature),
            max_steps=self.settings.max_dev_steps_per_run,
            max_debug_iterations=self.settings.max_debug_iterations,
        )

    async def execute_conversation_task(
        self,
        *,
        conversation_id: str,
        user_message: str,
        actor: str,
        specialist_hint: Optional[str] = None,
        background: bool = False,
        idempotency_key: Optional[str] = None,
    ) -> tuple[TaskSubmissionResult, Optional[RoutingDecision]]:
        """
        Execute a general or specialist conversation workflow through the shared
        `UniversalTaskEngine`, supporting both sync and durable background runs.
        """
        base_llm = self.get_llm()
        classification = await classify_request(base_llm, user_message)
        chosen_specialist = (
            specialist_hint.strip().lower()
            if specialist_hint and specialist_hint.strip()
            else classification.specialist
        )
        routing_holder: Dict[str, Optional[RoutingDecision]] = {"decision": None}

        async def _run_turn(tracked_task: TaskRecord, cancel_event: object) -> Dict[str, object]:
            routing = await self.select_llm_for_task(
                task_complexity=classification.complexity,
                messages=[{"role": "user", "content": user_message}],
            )
            routing_holder["decision"] = routing
            workflow = self.build_workflow(
                llm_override=routing.llm,
                routing_decision=routing,
                task_complexity=classification.complexity,
            )
            result = await workflow.run(
                conversation_id=conversation_id,
                task_id=tracked_task.id,
                user_message=user_message,
                actor=actor,
                cancel_event=cancel_event,  # type: ignore[arg-type]
                specialist_hint=specialist_hint,
                classification=classification.model_dump(),
            )
            if workflow.last_routing is not None:
                routing_holder["decision"] = workflow.last_routing
            return result

        submission = await self.task_engine.submit_task(
            conversation_id=conversation_id,
            description=user_message[:200],
            runner_factory=_run_turn,
            interpreted_objective=classification.interpreted_objective or user_message[:300],
            specialist=chosen_specialist,
            task_kind="assistant" if chosen_specialist == "general" else chosen_specialist,
            idempotency_key=idempotency_key,
            initial_status=TaskStatus.QUEUED if background else TaskStatus.THINKING,
            actor=actor,
            background=background,
        )
        return submission, routing_holder["decision"]

    async def start_autonomous_task(
        self,
        *,
        goal: str,
        actor: str,
        conversation_id: Optional[str] = None,
        specialist_hint: Optional[str] = None,
        idempotency_key: Optional[str] = None,
    ) -> TaskRecord:
        """
        Persist user input, extract trusted user memories, and start a durable
        background workflow task via `UniversalTaskEngine`.
        """
        conv = None
        if conversation_id:
            conv = await self.db.get_conversation(conversation_id)
        if conv is None:
            conv = await self.db.create_conversation(title=goal[:60] or "Autonomous Task")

        await self.db.add_message(conversation_id=conv.id, role="user", content=goal)
        if self.settings.auto_extract_memories:
            await auto_extract_and_store(goal, self.memory_store)

        submission, _ = await self.execute_conversation_task(
            conversation_id=conv.id,
            user_message=goal,
            actor=actor,
            specialist_hint=specialist_hint,
            background=True,
            idempotency_key=idempotency_key,
        )
        return submission.task


def get_container(request: Request) -> JarvisContainer:
    return request.app.state.jarvis
