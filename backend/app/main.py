from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api import (
    routes_approvals,
    routes_chat,
    routes_health,
    routes_memory,
    routes_ops,
    routes_projects,
    routes_rag,
    routes_settings,
    routes_tasks,
    routes_tools,
    routes_voice,
)
from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.core.logging import setup_logging
from app.database.sqlite import SQLiteDatabase
from app.services.container import JarvisContainer
from app.services.llm_provider import LLMProvider

logger = logging.getLogger(__name__)


def create_app(
    settings_override: Optional[Settings] = None,
    llm_override: Optional[LLMProvider] = None,
) -> FastAPI:
    settings = settings_override or get_settings()
    setup_logging(settings.jarvis_log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        for d in settings.resolved_approved_directories():
            d.mkdir(parents=True, exist_ok=True)
        settings.resolved_workspace_root().mkdir(parents=True, exist_ok=True)

        db = SQLiteDatabase(settings.resolved_database_path())
        await db.connect()
        container = JarvisContainer(settings=settings, db=db, llm_override=llm_override)

        saved = await db.get_setting("runtime_settings")
        if saved and not llm_override:
            container.runtime_provider = saved.get("llm_provider", container.runtime_provider)
            container.runtime_model = saved.get("llm_model", container.runtime_model)
            container.runtime_temperature = saved.get(
                "llm_temperature", container.runtime_temperature
            )
            container.runtime_routing_mode = saved.get(
                "model_routing_mode", container.runtime_routing_mode
            )
            container.runtime_cloud_enabled = saved.get(
                "cloud_routing_enabled", container.runtime_cloud_enabled
            )
            container.runtime_cloud_budget = saved.get(
                "cloud_daily_token_budget", container.runtime_cloud_budget
            )

        app.state.jarvis = container
        await container.task_engine.recover_interrupted_tasks()
        await container.dev_run_manager.recover_interrupted_runs()
        if settings.enable_background_scheduler:
            container.scheduler.start()
        logger.info(
            "JARVIS backend started (provider=%s, model=%s)",
            container.runtime_provider,
            container.runtime_model,
        )
        try:
            yield
        finally:
            await container.dev_run_manager.shutdown()
            await container.task_engine.shutdown()
            await container.scheduler.stop()
            await db.close()
            logger.info("JARVIS backend stopped.")

    app = FastAPI(
        title="JARVIS AI — Personal Autonomous Operating Assistant",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.resolved_allowed_origins(),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

    app.include_router(routes_health.router)
    app.include_router(routes_chat.router)
    app.include_router(routes_tasks.router)
    app.include_router(routes_approvals.router)
    app.include_router(routes_memory.router)
    app.include_router(routes_rag.router)
    app.include_router(routes_ops.router)
    app.include_router(routes_projects.router)
    app.include_router(routes_tools.router)
    app.include_router(routes_settings.router)
    app.include_router(routes_voice.router)

    frontend_src = PROJECT_ROOT / "frontend" / "src"
    frontend_public = PROJECT_ROOT / "frontend" / "public"
    if frontend_public.exists():
        app.mount("/public", StaticFiles(directory=str(frontend_public)), name="public")
    if frontend_src.exists():
        app.mount("/static", StaticFiles(directory=str(frontend_src)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_dashboard() -> FileResponse:
            return FileResponse(str(frontend_src / "index.html"))

        @app.get("/manifest.json", include_in_schema=False)
        async def serve_manifest() -> FileResponse:
            return FileResponse(str(frontend_public / "manifest.json"))

        @app.get("/sw.js", include_in_schema=False)
        async def serve_sw() -> FileResponse:
            return FileResponse(
                str(frontend_public / "sw.js"),
                media_type="application/javascript",
            )

    return app


app = create_app()
