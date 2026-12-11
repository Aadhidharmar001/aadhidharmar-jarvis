from __future__ import annotations

from typing import Any, Dict, Optional

from app.core.logging import redact_secrets
from app.database.sqlite import SQLiteDatabase


class AuditLogger:
    """Writes immutable security & tool execution audit records to SQLite."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self.db = db

    async def log(
        self,
        *,
        actor: str,
        action: str,
        decision: str,
        outcome: str,
        tool_name: Optional[str] = None,
        permission_level: Optional[int] = None,
        parameters: Optional[Dict[str, Any]] = None,
        action_hash: Optional[str] = None,
        details: Optional[str] = None,
    ) -> None:
        safe_details = redact_secrets(details) if details else None
        await self.db.add_audit_log(
            actor=actor,
            action=action,
            decision=decision,
            outcome=outcome,
            tool_name=tool_name,
            permission_level=permission_level,
            parameters=parameters or {},
            action_hash=action_hash,
            details=safe_details,
        )
