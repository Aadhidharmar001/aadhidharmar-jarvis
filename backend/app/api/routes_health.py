from __future__ import annotations

from fastapi import APIRouter, Depends

from app.models.schemas import HealthResponse
from app.services.container import JarvisContainer, get_container

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    container: JarvisContainer = Depends(get_container),
) -> HealthResponse:
    db_ok = await container.db.ping()
    llm = container.get_llm()
    llm_ok, llm_detail = await llm.check_health()
    approved = [str(d) for d in container.settings.resolved_approved_directories()]
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        version="1.0.0",
        milestone=6,
        database_ok=db_ok,
        llm_provider=llm.provider_name,
        llm_model=llm.model_name,
        llm_reachable=llm_ok,
        llm_detail=llm_detail,
        approved_directories=approved,
        auth_enabled=bool(container.settings.jarvis_api_token.strip()),
    )
