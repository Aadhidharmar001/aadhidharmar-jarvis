from __future__ import annotations

import base64
import time
from datetime import datetime, timezone
from email.message import EmailMessage
from typing import Any, Dict, List, Optional

import httpx

from app.core.config import Settings
from app.core.exceptions import ToolExecutionError


class GoogleWorkspaceClient:
    """Authorized Google Workspace (Gmail & Calendar) OAuth2 REST client."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._access_token: Optional[str] = None
        self._expires_at: float = 0.0

    def is_configured(self) -> bool:
        return bool(
            self.settings.google_client_id.strip()
            and self.settings.google_client_secret.strip()
            and self.settings.google_refresh_token.strip()
        )

    async def _get_access_token(self) -> str:
        if not self.is_configured():
            raise ToolExecutionError(
                "Google Workspace is not configured. Set GOOGLE_CLIENT_ID, "
                "GOOGLE_CLIENT_SECRET, and GOOGLE_REFRESH_TOKEN in .env."
            )
        if self._access_token and time.monotonic() < self._expires_at - 30:
            return self._access_token

        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "client_id": self.settings.google_client_id.strip(),
                    "client_secret": self.settings.google_client_secret.strip(),
                    "refresh_token": self.settings.google_refresh_token.strip(),
                    "grant_type": "refresh_token",
                },
            )
            if resp.status_code >= 400:
                raise ToolExecutionError(
                    f"Google OAuth token refresh failed ({resp.status_code})."
                )
            data = resp.json()
            token = data.get("access_token")
            if not token:
                raise ToolExecutionError("Google OAuth response missing access_token.")
            self._access_token = token
            self._expires_at = time.monotonic() + float(data.get("expires_in", 3600))
            return token

    async def list_gmail_messages(
        self, *, query: str = "", max_results: int = 8
    ) -> List[Dict[str, Any]]:
        token = await self._get_access_token()
        headers = {"Authorization": f"Bearer {token}"}
        params: Dict[str, Any] = {"maxResults": max_results}
        if query.strip():
            params["q"] = query.strip()

        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                "https://gmail.googleapis.com/gmail/v1/users/me/messages",
                headers=headers,
                params=params,
            )
            resp.raise_for_status()
            ids = [m["id"] for m in resp.json().get("messages", [])]

            messages: List[Dict[str, Any]] = []
            for msg_id in ids[:max_results]:
                detail = await client.get(
                    f"https://gmail.googleapis.com/gmail/v1/users/me/messages/{msg_id}",
                    headers=headers,
                    params={"format": "metadata", "metadataHeaders": ["From", "Subject", "Date"]},
                )
                if detail.status_code != 200:
                    continue
                d = detail.json()
                hdrs = {
                    h["name"].lower(): h["value"]
                    for h in d.get("payload", {}).get("headers", [])
                }
                messages.append(
                    {
                        "id": msg_id,
                        "from": hdrs.get("from", ""),
                        "subject": hdrs.get("subject", "(No Subject)"),
                        "date": hdrs.get("date", ""),
                        "snippet": d.get("snippet", ""),
                    }
                )
            return messages

    async def send_gmail_message(
        self, *, to: str, subject: str, body: str
    ) -> Dict[str, Any]:
        token = await self._get_access_token()
        msg = EmailMessage()
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content(body)
        encoded = base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")

        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                "https://gmail.googleapis.com/gmail/v1/users/me/messages/send",
                headers={"Authorization": f"Bearer {token}"},
                json={"raw": encoded},
            )
            resp.raise_for_status()
            data = resp.json()
            return {"sent": True, "id": data.get("id"), "to": to, "subject": subject}

    async def list_calendar_events(self, *, max_results: int = 10) -> List[Dict[str, Any]]:
        token = await self._get_access_token()
        now_iso = datetime.now(timezone.utc).isoformat()
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                "https://www.googleapis.com/calendar/v3/calendars/primary/events",
                headers={"Authorization": f"Bearer {token}"},
                params={
                    "timeMin": now_iso,
                    "maxResults": max_results,
                    "singleEvents": "true",
                    "orderBy": "startTime",
                },
            )
            resp.raise_for_status()
            items = resp.json().get("items", [])
            return [
                {
                    "id": ev.get("id"),
                    "summary": ev.get("summary", "(Untitled)"),
                    "start": ev.get("start", {}).get("dateTime") or ev.get("start", {}).get("date"),
                    "end": ev.get("end", {}).get("dateTime") or ev.get("end", {}).get("date"),
                    "location": ev.get("location", ""),
                }
                for ev in items
            ]

    async def create_calendar_event(
        self,
        *,
        summary: str,
        start_iso: str,
        end_iso: str,
        description: str = "",
    ) -> Dict[str, Any]:
        token = await self._get_access_token()
        payload = {
            "summary": summary,
            "description": description,
            "start": {"dateTime": start_iso},
            "end": {"dateTime": end_iso},
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                "https://www.googleapis.com/calendar/v3/calendars/primary/events",
                headers={"Authorization": f"Bearer {token}"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            return {
                "created": True,
                "id": data.get("id"),
                "summary": data.get("summary"),
                "htmlLink": data.get("htmlLink", ""),
            }
