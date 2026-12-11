from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/core/config.py -> parents[3] is jarvis-ai/
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    jarvis_host: str = Field(default="127.0.0.1", alias="JARVIS_HOST")
    jarvis_port: int = Field(default=8000, alias="JARVIS_PORT")
    jarvis_env: str = Field(default="development", alias="JARVIS_ENV")
    jarvis_log_level: str = Field(default="INFO", alias="JARVIS_LOG_LEVEL")
    jarvis_api_token: str = Field(default="", alias="JARVIS_API_TOKEN")

    # LLM
    llm_provider: str = Field(default="ollama", alias="LLM_PROVIDER")
    llm_model: str = Field(default="llama3.2", alias="LLM_MODEL")
    llm_temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")
    llm_timeout_seconds: int = Field(default=120, alias="LLM_TIMEOUT_SECONDS")

    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")

    # Security
    approved_directories: str = Field(
        default="./data/documents", alias="APPROVED_DIRECTORIES"
    )
    workspace_root: str = Field(
        default="./data/workspaces", alias="WORKSPACE_ROOT"
    )
    rate_limit_requests_per_minute: int = Field(
        default=60, alias="RATE_LIMIT_REQUESTS_PER_MINUTE"
    )
    tool_execution_timeout_seconds: int = Field(
        default=20, alias="TOOL_EXECUTION_TIMEOUT_SECONDS"
    )
    command_execution_timeout_seconds: int = Field(
        default=45, alias="COMMAND_EXECUTION_TIMEOUT_SECONDS"
    )
    max_tool_calls_per_turn: int = 5
    max_dev_steps_per_run: int = Field(default=24, alias="MAX_DEV_STEPS_PER_RUN")
    max_debug_iterations: int = Field(default=4, alias="MAX_DEBUG_ITERATIONS")

    # Execution Isolation & Resource Limits
    execution_isolation_backend: str = Field(
        default="none", alias="EXECUTION_ISOLATION_BACKEND"
    )  # "none" | "docker"
    docker_sandbox_image: str = Field(
        default="python:3.12-slim", alias="DOCKER_SANDBOX_IMAGE"
    )
    sandbox_memory_limit_mb: int = Field(default=512, alias="SANDBOX_MEMORY_LIMIT_MB")
    sandbox_cpu_percent: int = Field(default=75, alias="SANDBOX_CPU_PERCENT")
    sandbox_max_processes: int = Field(default=32, alias="SANDBOX_MAX_PROCESSES")
    allow_unisolated_autonomous_execution: bool = Field(
        default=False, alias="ALLOW_UNISOLATED_AUTONOMOUS_EXECUTION"
    )

    # Hybrid Model Routing
    model_routing_mode: str = Field(default="local_only", alias="MODEL_ROUTING_MODE")
    cloud_routing_enabled: bool = Field(
        default=False, alias="CLOUD_ROUTING_ENABLED"
    )
    cloud_daily_token_budget: int = Field(
        default=200000, alias="CLOUD_DAILY_TOKEN_BUDGET"
    )

    # Milestone 2: Automation & Sandboxing
    enable_browser_automation: bool = Field(
        default=True, alias="ENABLE_BROWSER_AUTOMATION"
    )
    browser_headless: bool = Field(default=True, alias="BROWSER_HEADLESS")
    browser_timeout_seconds: int = Field(default=25, alias="BROWSER_TIMEOUT_SECONDS")
    enable_desktop_control: bool = Field(
        default=True, alias="ENABLE_DESKTOP_CONTROL"
    )
    enable_python_sandbox: bool = Field(
        default=True, alias="ENABLE_PYTHON_SANDBOX"
    )
    python_sandbox_timeout_seconds: int = Field(
        default=15, alias="PYTHON_SANDBOX_TIMEOUT_SECONDS"
    )

    # Milestone 3: Vector RAG & Memory Intelligence
    embedding_provider: str = Field(default="local", alias="EMBEDDING_PROVIDER")
    ollama_embedding_model: str = Field(
        default="nomic-embed-text", alias="OLLAMA_EMBEDDING_MODEL"
    )
    rag_chunk_size: int = Field(default=800, alias="RAG_CHUNK_SIZE")
    rag_chunk_overlap: int = Field(default=120, alias="RAG_CHUNK_OVERLAP")
    auto_extract_memories: bool = Field(default=True, alias="AUTO_EXTRACT_MEMORIES")

    # Milestone 4: Google Workspace (Optional OAuth2)
    google_client_id: str = Field(default="", alias="GOOGLE_CLIENT_ID")
    google_client_secret: str = Field(default="", alias="GOOGLE_CLIENT_SECRET")
    google_refresh_token: str = Field(default="", alias="GOOGLE_REFRESH_TOKEN")

    # Milestone 5: Remote Access / Tailscale CORS
    allowed_origins: str = Field(
        default="http://127.0.0.1:8000,http://localhost:8000",
        alias="ALLOWED_ORIGINS",
    )

    # Milestone 6: Background Scheduler & Proactive Ops
    enable_background_scheduler: bool = Field(
        default=True, alias="ENABLE_BACKGROUND_SCHEDULER"
    )
    scheduler_interval_seconds: int = Field(
        default=15, alias="SCHEDULER_INTERVAL_SECONDS"
    )

    # Database
    database_path: str = Field(
        default="./data/memory/jarvis.db", alias="DATABASE_PATH"
    )

    def resolved_database_path(self) -> Path:
        p = Path(self.database_path)
        if not p.is_absolute():
            p = (PROJECT_ROOT / p).resolve()
        return p

    def resolved_workspace_root(self) -> Path:
        p = Path(self.workspace_root)
        if not p.is_absolute():
            p = (PROJECT_ROOT / p).resolve()
        else:
            p = p.resolve()
        return p

    def resolved_approved_directories(self) -> List[Path]:
        dirs: List[Path] = []
        for raw in self.approved_directories.split(","):
            item = raw.strip()
            if not item:
                continue
            p = Path(item)
            if not p.is_absolute():
                p = (PROJECT_ROOT / p).resolve()
            else:
                p = p.resolve()
            dirs.append(p)
        return dirs

    def resolved_allowed_origins(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
