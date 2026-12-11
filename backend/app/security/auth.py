from __future__ import annotations

import hmac
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import Settings, get_settings

_bearer = HTTPBearer(auto_error=False)


class RateLimiter:
    """In-memory sliding-window rate limiter per client key."""

    def __init__(self, max_requests_per_minute: int = 60) -> None:
        self.max_rpm = max(1, max_requests_per_minute)
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, key: str, limit_override: Optional[int] = None) -> None:
        now = time.monotonic()
        window_start = now - 60.0
        effective_limit = max(1, limit_override if limit_override is not None else self.max_rpm)
        q = self._hits[key]
        while q and q[0] < window_start:
            q.popleft()
        if len(q) >= effective_limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please wait before sending more requests.",
            )
        q.append(now)


_rate_limiter: Optional[RateLimiter] = None


def get_rate_limiter(settings: Settings = Depends(get_settings)) -> RateLimiter:
    global _rate_limiter
    if _rate_limiter is None or _rate_limiter.max_rpm != settings.rate_limit_requests_per_minute:
        _rate_limiter = RateLimiter(settings.rate_limit_requests_per_minute)
    return _rate_limiter


async def require_auth(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
    settings: Settings = Depends(get_settings),
    limiter: RateLimiter = Depends(get_rate_limiter),
) -> str:
    """
    Validate bearer token when JARVIS_API_TOKEN is configured.
    Also enforces rate limiting per client IP.
    """
    jarvis = getattr(request.app.state, "jarvis", None)
    active_settings = jarvis.settings if jarvis is not None else settings
    if jarvis is not None:
        app_limiter = getattr(request.app.state, "rate_limiter", None)
        if (
            app_limiter is None
            or app_limiter.max_rpm != active_settings.rate_limit_requests_per_minute
        ):
            app_limiter = RateLimiter(active_settings.rate_limit_requests_per_minute)
            request.app.state.rate_limiter = app_limiter
        limiter = app_limiter

    client_ip = request.client.host if request.client else "unknown"
    is_read = request.method.upper() in ("GET", "HEAD", "OPTIONS")
    bucket_key = f"{client_ip}:read" if is_read else f"{client_ip}:write"
    limit_override = (
        max(300, active_settings.rate_limit_requests_per_minute * 5)
        if is_read
        else active_settings.rate_limit_requests_per_minute
    )
    limiter.check(bucket_key, limit_override=limit_override)

    expected = active_settings.jarvis_api_token.strip()
    if not expected:
        # Local development mode without token: only allow loopback hosts
        if active_settings.jarvis_host not in ("127.0.0.1", "localhost", "::1"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="JARVIS_API_TOKEN must be configured when binding to non-loopback host.",
            )
        return "local-user"

    if not credentials or not hmac.compare_digest(credentials.credentials, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing bearer token.",
        )
    return "authenticated-user"
