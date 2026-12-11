from __future__ import annotations


class JarvisError(Exception):
    """Base exception for JARVIS backend."""


class SecurityViolationError(JarvisError):
    """Raised when an action violates security policy or sandboxing."""


class ApprovalRequiredError(JarvisError):
    """Raised when a Level 2 tool requires explicit human approval."""

    def __init__(self, approval_id: str, tool_name: str, message: str) -> None:
        super().__init__(message)
        self.approval_id = approval_id
        self.tool_name = tool_name


class ToolExecutionError(JarvisError):
    """Raised when a tool fails during execution."""


class LLMProviderError(JarvisError):
    """Raised when the configured LLM provider is unavailable or errors."""
