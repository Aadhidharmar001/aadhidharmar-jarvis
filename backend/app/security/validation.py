from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from app.core.exceptions import SecurityViolationError
from app.core.logging import redact_secrets

_SECRET_CHECK_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{16,}"),
    re.compile(r"(?:password|secret|api_key|private_key)\s*[:=]\s*\S{6,}", re.IGNORECASE),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
]


def contains_secret(text: str) -> bool:
    """Return True if text appears to contain an API key, password, or private key."""
    if not text:
        return False
    return any(p.search(text) for p in _SECRET_CHECK_PATTERNS)


def validate_approved_path(raw_path: str, approved_dirs: Iterable[Path]) -> Path:
    """
    Resolve raw_path and verify it is strictly contained within one of approved_dirs.
    Prevents path traversal (../), symlink escapes, and arbitrary drive access.
    """
    if not raw_path or "\x00" in raw_path:
        raise SecurityViolationError("Invalid empty or null-byte path.")

    approved_list = [d.resolve() for d in approved_dirs]
    if not approved_list:
        raise SecurityViolationError("No approved directories are configured.")

    candidate = Path(raw_path)
    if not candidate.is_absolute():
        # Resolve relative paths against the first approved directory
        candidate = approved_list[0] / candidate

    resolved = candidate.resolve()
    for base in approved_list:
        if resolved == base or resolved.is_relative_to(base):
            return resolved

    raise SecurityViolationError(
        f"Access denied: path '{raw_path}' is outside approved directories."
    )


def wrap_untrusted_output(source: str, content: str, max_chars: int = 8000) -> str:
    """
    Wrap external/tool output with clear provenance markers and redact secrets
    to mitigate indirect prompt injection.
    """
    cleaned = redact_secrets(content or "")
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars] + "\n...[truncated]"
    return (
        f"[BEGIN UNTRUSTED TOOL OUTPUT: {source}]\n"
        f"{cleaned}\n"
        f"[END UNTRUSTED TOOL OUTPUT: {source}]"
    )
