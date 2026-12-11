from __future__ import annotations

import json
from typing import Dict, List, Optional

from fastapi import Request
from pydantic import BaseModel, Field

from app.agents.dev_agent import DevAgent
from app.core.config import Settings
from app.database.sqlite import SQLiteDatabase
from app.execution.runner import ControlledCommandRunner
from app.memory.embeddings import EmbeddingService
from app.memory.rag import DocumentRAGService
from app.memory.store import MemoryStore
from app.models.schemas import PermissionLevel, TaskStatus
from app.security.audit import AuditLogger
from app.security.policy import SecurityPolicy
from app.services.briefing import BriefingService
from app.services.google_workspace import GoogleWorkspaceClient
from app.services.llm_provider import LLMProvider, build_llm_provider
from app.services.model_router import HybridModelRouter, RoutingDecision
from app.services.scheduler import ProactiveScheduler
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
        self.workspace_manager = WorkspaceManager(settings=settings, db=db)
        self.command_runner = ControlledCommandRunner(settings=settings)
        self.model_router = HybridModelRouter(
            settings=settings, db=db, audit=self.audit
        )
        self.tool_registry = ToolRegistry(
            db=db,
            policy=self.policy,
            audit=self.audit,
            workspace_manager=self.workspace_manager,
        )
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
            # Ensure project exists in authorized mode if newly requested
            existing = await self.db.get_workspace_project_by_name(args.project_name)
            if not existing:
                await self.workspace_manager.create_project(
                    name=args.project_name,
                    description=args.goal[:200],
                    autonomy_mode="authorized_workspace",
                    private_local_only=True,
                )
            proj, _ = await self.workspace_manager.resolve_project(args.project_name)
            conv = await self.db.create_conversation(title=f"Tool Dev: {proj.name}")
            task = await self.db.create_task(
                conversation_id=conv.id,
                description=f"[{proj.name}] {args.goal[:180]}",
                status=TaskStatus.PLANNING,
            )
            routing = await self.select_llm_for_task(
                task_complexity="complex_dev",
                private_local_only=proj.private_local_only,
                messages=[{"role": "user", "content": args.goal}],
            )
            agent = self.build_dev_agent(llm_override=routing.llm)
            run = await agent.run(
                project_name=proj.name,
                goal=args.goal,
                actor="supervisor-tool",
                conversation_id=conv.id,
                task_id=task.id,
            )
            return json.dumps(run.model_dump(), indent=2)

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

    def build_workflow(self, llm_override: Optional[LLMProvider] = None) -> JarvisWorkflow:
        return JarvisWorkflow(
            db=self.db,
            memory_store=self.memory_store,
            tool_registry=self.tool_registry,
            llm=llm_override or self.get_llm(),
            rag_service=self.rag_service,
            temperature=self.runtime_temperature,
            max_tool_calls=self.settings.max_tool_calls_per_turn,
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


def get_container(request: Request) -> JarvisContainer:
    return request.app.state.jarvis
