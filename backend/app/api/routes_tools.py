from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from app.models.schemas import AuditLogRecord, ToolSpec
from app.security.auth import require_auth
from app.security.validation import validate_approved_path
from app.services.container import JarvisContainer, get_container
from app.tools.desktop_tools import collect_system_telemetry_sync

router = APIRouter(prefix="/api", tags=["tools"])


@router.get("/tools", response_model=List[ToolSpec])
async def list_tools(
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> List[ToolSpec]:
    return container.tool_registry.list_specs()


@router.get("/audit", response_model=List[AuditLogRecord])
async def list_audit_logs(
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> List[AuditLogRecord]:
    return await container.db.list_audit_logs(limit=50)


@router.get("/telemetry")
async def get_telemetry(
    _: str = Depends(require_auth),
) -> Dict[str, Any]:
    """Return live host CPU, RAM, battery, and active window telemetry for the HUD."""
    return await asyncio.to_thread(collect_system_telemetry_sync)


@router.get("/screenshots/{filename}")
async def get_screenshot(
    filename: str,
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> FileResponse:
    """Serve a captured screenshot strictly from the approved _screenshots directory."""
    safe_name = Path(filename).name
    if not safe_name.lower().endswith(".png"):
        raise HTTPException(status_code=400, detail="Only .png screenshots can be served.")
    approved = container.settings.resolved_approved_directories()
    target = validate_approved_path(f"_screenshots/{safe_name}", approved)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Screenshot not found.")
    return FileResponse(str(target), media_type="image/png")
