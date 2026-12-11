from __future__ import annotations

import json
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import httpx
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.exceptions import ToolExecutionError
from app.memory.store import MemoryStore
from app.models.schemas import PermissionLevel
from app.security.validation import validate_approved_path
from app.tools.registry import RegisteredTool, ToolRegistry


class EmptyInput(BaseModel):
    pass


class ListFilesInput(BaseModel):
    subdirectory: str = Field(
        default="",
        description="Optional relative path inside approved documents folder.",
    )


class ReadFileInput(BaseModel):
    path: str = Field(..., description="File path inside an approved directory.")
    max_chars: int = Field(default=4000, ge=100, le=20000)


class WriteFileInput(BaseModel):
    path: str = Field(..., description="Target file path inside an approved directory.")
    content: str = Field(..., max_length=50000)


class WebSearchInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=300)
    max_results: int = Field(default=5, ge=1, le=10)


class RecallMemoryInput(BaseModel):
    query: str = Field(default="", max_length=200)


class RestrictedDeleteInput(BaseModel):
    target: str = Field(..., description="Restricted target")


def register_builtin_tools(
    registry: ToolRegistry,
    settings: Settings,
    memory_store: MemoryStore,
) -> None:
    """Register Milestone 1 safe Level 1, Level 2, and guarded Level 3 tools."""
    timeout = settings.tool_execution_timeout_seconds

    async def handle_system_health(_: EmptyInput) -> str:
        approved = settings.resolved_approved_directories()
        disk = shutil.disk_usage(approved[0] if approved else Path.cwd())
        info = {
            "os": f"{platform.system()} {platform.release()}",
            "python_version": platform.python_version(),
            "utc_time": datetime.now(timezone.utc).isoformat(),
            "disk_free_gb": round(disk.free / (1024**3), 2),
            "approved_directories": [str(d) for d in approved],
        }
        return json.dumps(info, indent=2)

    async def handle_list_files(args: ListFilesInput) -> str:
        approved = settings.resolved_approved_directories()
        for d in approved:
            d.mkdir(parents=True, exist_ok=True)
        target = validate_approved_path(args.subdirectory or ".", approved)
        if not target.exists():
            return "Directory does not exist."
        entries: List[str] = []
        for item in sorted(target.iterdir()):
            if item.name.startswith("."):
                continue
            kind = "DIR" if item.is_dir() else f"FILE ({item.stat().st_size} bytes)"
            entries.append(f"{item.name} — {kind}")
        return "\n".join(entries) if entries else "No files found in approved directory."

    async def handle_read_file(args: ReadFileInput) -> str:
        approved = settings.resolved_approved_directories()
        target = validate_approved_path(args.path, approved)
        if not target.is_file():
            raise ToolExecutionError(f"File not found: {args.path}")
        text = target.read_text(encoding="utf-8", errors="replace")
        return text[: args.max_chars]

    async def handle_write_file(args: WriteFileInput) -> str:
        approved = settings.resolved_approved_directories()
        target = validate_approved_path(args.path, approved)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(args.content, encoding="utf-8")
        return f"Successfully wrote {len(args.content)} characters to {target.name}."

    async def handle_web_search(args: WebSearchInput) -> str:
        results: List[str] = []
        # 1) Try full web search via duckduckgo-search (DDGS)
        try:
            import asyncio
            from duckduckgo_search import DDGS

            def _ddg_search() -> List[dict]:
                with DDGS() as ddgs:
                    return list(ddgs.text(args.query, max_results=args.max_results))

            hits = await asyncio.wait_for(
                asyncio.to_thread(_ddg_search),
                timeout=min(timeout, 15),
            )
            for h in hits[: args.max_results]:
                title = h.get("title", "").strip()
                href = h.get("href", "").strip()
                body = h.get("body", "").strip()
                results.append(f"- {title}: {body} ({href})")
        except Exception:
            pass

        if results:
            return "\n".join(results[: args.max_results])

        # 2) Fallback: DuckDuckGo Instant Answer JSON API
        url = "https://api.duckduckgo.com/"
        params = {
            "q": args.query,
            "format": "json",
            "no_html": "1",
            "skip_disambig": "1",
        }
        async with httpx.AsyncClient(timeout=min(timeout, 15)) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()

        if data.get("AbstractText"):
            results.append(
                f"Summary: {data['AbstractText']} (Source: {data.get('AbstractURL', 'DuckDuckGo')})"
            )
        for topic in data.get("RelatedTopics", []):
            if isinstance(topic, dict) and topic.get("Text"):
                results.append(
                    f"- {topic['Text']} ({topic.get('FirstURL', '')})"
                )
            if len(results) >= args.max_results:
                break

        if not results:
            return f"No web search results returned for '{args.query}'."
        return "\n".join(results[: args.max_results])

    async def handle_recall_memory(args: RecallMemoryInput) -> str:
        items = await memory_store.recall(query=args.query or None, limit=10)
        if not items:
            return "No matching personal memories found."
        return "\n".join(f"- [{m.category.value}] {m.content}" for m in items)

    async def handle_restricted_delete(_: RestrictedDeleteInput) -> str:
        raise RuntimeError("Should never execute Level 3 restricted tool.")

    registry.register(
        RegisteredTool(
            name="get_system_health",
            description="Check local Windows OS, Python runtime, disk space, and approved directories.",
            input_model=EmptyInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout,
            handler=handle_system_health,
        )
    )
    registry.register(
        RegisteredTool(
            name="list_approved_files",
            description="List files and folders inside JARVIS approved directories.",
            input_model=ListFilesInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout,
            handler=handle_list_files,
        )
    )
    registry.register(
        RegisteredTool(
            name="read_approved_file",
            description="Read a text document from JARVIS approved directories.",
            input_model=ReadFileInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout,
            handler=handle_read_file,
        )
    )
    registry.register(
        RegisteredTool(
            name="web_search",
            description="Search the web for factual information and source URLs.",
            input_model=WebSearchInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout,
            handler=handle_web_search,
        )
    )
    registry.register(
        RegisteredTool(
            name="recall_memory",
            description="Retrieve relevant personal memories and user preferences.",
            input_model=RecallMemoryInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout,
            handler=handle_recall_memory,
        )
    )
    registry.register(
        RegisteredTool(
            name="write_approved_file",
            description="Create or overwrite a document inside JARVIS approved directories (requires human approval).",
            input_model=WriteFileInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout,
            handler=handle_write_file,
        )
    )
    registry.register(
        RegisteredTool(
            name="delete_system_data",
            description="Restricted destructive operation (always blocked).",
            input_model=RestrictedDeleteInput,
            permission_level=PermissionLevel.RESTRICTED,
            timeout_seconds=timeout,
            handler=handle_restricted_delete,
        )
    )
