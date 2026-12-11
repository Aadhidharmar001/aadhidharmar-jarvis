from __future__ import annotations

from fastapi import APIRouter, Depends

from app.models.schemas import SettingsPayload
from app.security.auth import require_auth
from app.services.container import JarvisContainer, get_container

router = APIRouter(prefix="/api/settings", tags=["settings"])


@router.get("", response_model=SettingsPayload)
async def get_settings_route(
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> SettingsPayload:
    saved = await container.db.get_setting("runtime_settings")
    if saved:
        return SettingsPayload(**saved)
    return SettingsPayload(
        llm_provider=container.runtime_provider,
        llm_model=container.runtime_model,
        llm_temperature=container.runtime_temperature,
        voice_stt_mode="browser",
        voice_tts_mode="browser",
        wake_word_enabled=False,
        model_routing_mode=container.runtime_routing_mode,
        cloud_routing_enabled=container.runtime_cloud_enabled,
        cloud_daily_token_budget=container.runtime_cloud_budget,
    )


@router.put("", response_model=SettingsPayload)
async def update_settings_route(
    payload: SettingsPayload,
    actor: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> SettingsPayload:
    container.runtime_provider = payload.llm_provider
    container.runtime_model = payload.llm_model
    container.runtime_temperature = payload.llm_temperature
    container.runtime_routing_mode = payload.model_routing_mode
    container.runtime_cloud_enabled = payload.cloud_routing_enabled
    container.runtime_cloud_budget = payload.cloud_daily_token_budget
    await container.db.set_setting("runtime_settings", payload.model_dump())
    await container.audit.log(
        actor=actor,
        action="settings_update",
        decision="allowed",
        outcome="success",
        details=(
            f"provider={payload.llm_provider}, model={payload.llm_model}, "
            f"routing={payload.model_routing_mode}, cloud={payload.cloud_routing_enabled}"
        ),
    )
    return payload
