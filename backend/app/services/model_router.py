from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

from app.core.config import Settings
from app.database.sqlite import SQLiteDatabase
from app.security.audit import AuditLogger
from app.security.validation import contains_secret
from app.services.llm_provider import LLMProvider, build_llm_provider


@dataclass
class RoutingDecision:
    provider_name: str
    model_name: str
    reason: str
    used_cloud: bool
    llm: LLMProvider


class HybridModelRouter:
    """
    Privacy-first hybrid model router.
    Prioritizes local Ollama; routes to configured cloud providers ONLY with explicit opt-in,
    daily token budget headroom, and non-private/secret-free payloads.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        db: SQLiteDatabase,
        audit: AuditLogger,
    ) -> None:
        self.settings = settings
        self.db = db
        self.audit = audit

    def _has_cloud_credentials(self, provider: str) -> bool:
        if provider == "gemini":
            return bool(self.settings.gemini_api_key.strip())
        if provider == "openai":
            return bool(self.settings.openai_api_key.strip())
        return False

    def _pick_configured_cloud(self, preferred_provider: str) -> Optional[str]:
        if preferred_provider in ("gemini", "openai") and self._has_cloud_credentials(
            preferred_provider
        ):
            return preferred_provider
        if self._has_cloud_credentials("gemini"):
            return "gemini"
        if self._has_cloud_credentials("openai"):
            return "openai"
        return None

    async def select_provider(
        self,
        *,
        runtime_provider: str,
        runtime_model: str,
        routing_mode: str,
        cloud_enabled: bool,
        daily_budget: int,
        task_complexity: str = "standard",  # "standard" | "complex_dev"
        private_local_only: bool = False,
        messages: Optional[List[Dict[str, str]]] = None,
        local_failed: bool = False,
        llm_override: Optional[LLMProvider] = None,
    ) -> RoutingDecision:
        if llm_override is not None:
            return RoutingDecision(
                provider_name=llm_override.provider_name,
                model_name=llm_override.model_name,
                reason="test_or_explicit_override",
                used_cloud=False,
                llm=llm_override,
            )

        mode = (routing_mode or "local_only").lower().strip()
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        usage = await self.db.get_daily_usage(today)
        cloud_tokens_today = sum(
            v.get("tokens_used", 0)
            for k, v in usage.items()
            if k in ("gemini", "openai")
        )

        # Privacy & secret checks block external cloud upload
        has_secret = bool(
            messages
            and any(contains_secret(str(m.get("content", ""))) for m in messages)
        )
        cloud_candidate = self._pick_configured_cloud(runtime_provider)
        cloud_allowed = (
            cloud_enabled
            and mode != "local_only"
            and not private_local_only
            and not has_secret
            and cloud_candidate is not None
            and cloud_tokens_today < daily_budget
        )

        should_use_cloud = False
        reason = "default_local_ollama"

        if runtime_provider in ("gemini", "openai") and self._has_cloud_credentials(
            runtime_provider
        ):
            # User explicitly picked a cloud provider as their active runtime provider
            if not private_local_only and not has_secret and cloud_tokens_today < daily_budget:
                should_use_cloud = True
                cloud_candidate = runtime_provider
                reason = "explicit_runtime_cloud_provider"
            else:
                reason = "fallback_local_privacy_or_budget_guard"
        elif cloud_allowed and mode == "cloud_preferred":
            should_use_cloud = True
            reason = "user_cloud_preferred"
        elif cloud_allowed and mode == "hybrid_auto" and (
            local_failed or task_complexity == "complex_dev"
        ):
            should_use_cloud = True
            reason = (
                "hybrid_escalation_local_failed"
                if local_failed
                else "hybrid_escalation_complex_dev"
            )

        if should_use_cloud and cloud_candidate:
            model = (
                self.settings.gemini_model
                if cloud_candidate == "gemini"
                else self.settings.openai_model
            )
            if runtime_provider == cloud_candidate and runtime_model:
                model = runtime_model
            provider_obj = build_llm_provider(
                self.settings,
                provider_override=cloud_candidate,
                model_override=model,
            )
            return RoutingDecision(
                provider_name=cloud_candidate,
                model_name=model,
                reason=reason,
                used_cloud=True,
                llm=provider_obj,
            )

        local_model = (
            runtime_model
            if runtime_provider == "ollama" and runtime_model
            else self.settings.llm_model
        )
        local_obj = build_llm_provider(
            self.settings,
            provider_override="ollama",
            model_override=local_model,
        )
        return RoutingDecision(
            provider_name="ollama",
            model_name=local_model,
            reason=reason,
            used_cloud=False,
            llm=local_obj,
        )

    async def record_tokens(self, provider: str, tokens_estimated: int) -> None:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        await self.db.record_model_usage(today, provider, tokens_estimated)
