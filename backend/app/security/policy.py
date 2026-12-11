from __future__ import annotations

import hashlib
import json
from typing import Any, Dict

from app.core.exceptions import SecurityViolationError
from app.models.schemas import ApprovalRecord, ApprovalStatus, PermissionLevel


def canonical_json(data: Dict[str, Any]) -> str:
    """Produce deterministic JSON for cryptographic action-parameter binding."""
    return json.dumps(data or {}, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_action_hash(tool_name: str, arguments: Dict[str, Any]) -> str:
    """Compute SHA-256 hash tying a tool name to its exact canonical arguments."""
    payload = f"{tool_name}:{canonical_json(arguments)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SecurityPolicy:
    """Centralized 3-level authorization policy with authorized-workspace autonomy."""

    def evaluate(
        self,
        permission_level: PermissionLevel,
        *,
        autonomy_category: str = "standard",
        project_authorized: bool = False,
        autonomous_execution_allowed: bool = False,
    ) -> str:
        """
        Return policy decision:
          - 'allow' for Level 1 (Automatic)
          - 'allow_autonomous' for authorized workspace edits (or isolated tests)
          - 'require_approval' for Level 2 (Approval Required)
          - 'deny' for Level 3 (Restricted)
        """
        if permission_level == PermissionLevel.RESTRICTED:
            return "deny"
        if permission_level == PermissionLevel.AUTOMATIC:
            return "allow"
        if permission_level == PermissionLevel.APPROVAL_REQUIRED:
            if project_authorized and autonomy_category == "workspace_edit":
                return "allow_autonomous"
            if (
                project_authorized
                and autonomy_category == "workspace_test"
                and autonomous_execution_allowed
            ):
                return "allow_autonomous"
            return "require_approval"
        return "deny"

    def verify_approval(
        self,
        approval: ApprovalRecord,
        tool_name: str,
        arguments: Dict[str, Any],
    ) -> None:
        """
        Verify that an approval exists, is approved, and matches the exact
        tool_name and arguments via action_hash.
        """
        if approval.status != ApprovalStatus.APPROVED:
            raise SecurityViolationError(
                f"Approval {approval.id} is not approved (status={approval.status.value})."
            )
        expected_hash = compute_action_hash(tool_name, arguments)
        if approval.action_hash != expected_hash or approval.tool_name != tool_name:
            raise SecurityViolationError(
                "Approval parameter mismatch: requested action or parameters differ from approved action."
            )
