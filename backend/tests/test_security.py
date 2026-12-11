from __future__ import annotations

from pathlib import Path

import pytest

from app.core.exceptions import SecurityViolationError
from app.models.schemas import ApprovalRecord, ApprovalStatus, PermissionLevel
from app.security.policy import SecurityPolicy, compute_action_hash
from app.security.validation import contains_secret, validate_approved_path, wrap_untrusted_output


def test_path_sandbox_allows_inside_and_blocks_traversal(tmp_path: Path) -> None:
    approved = [tmp_path / "docs"]
    approved[0].mkdir()

    safe = validate_approved_path("notes/todo.txt", approved)
    assert safe.is_relative_to(approved[0].resolve())

    with pytest.raises(SecurityViolationError):
        validate_approved_path("../../Windows/System32/drivers/etc/hosts", approved)

    with pytest.raises(SecurityViolationError):
        validate_approved_path("C:\\Windows\\win.ini", approved)


def test_secret_detection_and_untrusted_output_wrapping() -> None:
    assert contains_secret("AIzaSyD1234567890abcdefghijklmnop")
    assert contains_secret("sk-proj-1234567890abcdef123456")
    assert not contains_secret("User prefers concise bullet points.")

    wrapped = wrap_untrusted_output("web_search", "Result with sk-1234567890abcdef12345")
    assert "[BEGIN UNTRUSTED TOOL OUTPUT: web_search]" in wrapped
    assert "sk-1234567890abcdef12345" not in wrapped
    assert "[REDACTED]" in wrapped


def test_policy_and_parameter_bound_approval() -> None:
    policy = SecurityPolicy()
    assert policy.evaluate(PermissionLevel.AUTOMATIC) == "allow"
    assert policy.evaluate(PermissionLevel.APPROVAL_REQUIRED) == "require_approval"
    assert policy.evaluate(PermissionLevel.RESTRICTED) == "deny"

    args = {"path": "note.txt", "content": "Hello"}
    action_hash = compute_action_hash("write_approved_file", args)
    approval = ApprovalRecord(
        id="ap-1",
        task_id="t-1",
        conversation_id="c-1",
        tool_name="write_approved_file",
        arguments=args,
        action_hash=action_hash,
        status=ApprovalStatus.APPROVED,
        reason="test",
        created_at="2026-01-01T00:00:00Z",
    )

    # Exact match passes
    policy.verify_approval(approval, "write_approved_file", args)

    # Parameter tampering fails!
    with pytest.raises(SecurityViolationError):
        policy.verify_approval(
            approval,
            "write_approved_file",
            {"path": "note.txt", "content": "TAMPERED"},
        )
