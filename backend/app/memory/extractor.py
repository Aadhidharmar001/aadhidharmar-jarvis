from __future__ import annotations

import re
from typing import List, Tuple

from app.memory.store import MemoryStore
from app.models.schemas import MemoryCategory, MemoryRecord
from app.security.validation import contains_secret

_EXTRACTION_RULES: List[Tuple[re.Pattern[str], MemoryCategory, int]] = [
    (
        re.compile(r"^(?:please\s+)?remember\s+(?:that\s+)?(.{6,280})$", re.IGNORECASE),
        MemoryCategory.FACT,
        7,
    ),
    (
        re.compile(r"\b(?:my name is|call me)\s+([A-Za-z][A-Za-z0-9 ._-]{1,60})", re.IGNORECASE),
        MemoryCategory.FACT,
        8,
    ),
    (
        re.compile(r"\b(?:i prefer|i always prefer|my preference is|my favorite\s+[a-z]+\s+is)\s+(.{2,240})", re.IGNORECASE),
        MemoryCategory.PREFERENCE,
        7,
    ),
    (
        re.compile(r"\b(?:always respond|always answer|please always)\s+(.{4,240})", re.IGNORECASE),
        MemoryCategory.INSTRUCTION,
        7,
    ),
    (
        re.compile(r"\b(?:i am working on|i'm working on|my project is)\s+(.{4,240})", re.IGNORECASE),
        MemoryCategory.PROJECT,
        7,
    ),
]


_UNTRUSTED_BLOCK_RE = re.compile(
    r"\[BEGIN UNTRUSTED TOOL OUTPUT\].*?(?:\[END UNTRUSTED TOOL OUTPUT\]|$)",
    re.DOTALL | re.IGNORECASE,
)


def extract_memory_candidates(user_message: str) -> List[Tuple[MemoryCategory, str, int]]:
    """Extract high-confidence durable preferences, instructions, projects, and facts."""
    sanitized = _UNTRUSTED_BLOCK_RE.sub(" ", user_message or "")
    text = re.sub(r"\s+", " ", sanitized).strip()
    if len(text) < 8 or len(text) > 1000:
        return []
    # Skip pure questions
    if text.endswith("?") and not text.lower().startswith("remember"):
        return []

    candidates: List[Tuple[MemoryCategory, str, int]] = []
    seen: set[str] = set()
    for pattern, category, importance in _EXTRACTION_RULES:
        match = pattern.search(text)
        if not match:
            continue
        snippet = match.group(0).strip().rstrip(".")
        if len(snippet) < 6 or contains_secret(snippet):
            continue
        norm = snippet.lower()
        if norm in seen:
            continue
        seen.add(norm)
        candidates.append((category, snippet, importance))
    return candidates


async def auto_extract_and_store(
    user_message: str,
    memory_store: MemoryStore,
) -> List[MemoryRecord]:
    """Extract safe durable memories from user_message and persist them."""
    saved: List[MemoryRecord] = []
    for category, content, importance in extract_memory_candidates(user_message):
        try:
            rec = await memory_store.remember(
                category=category,
                content=content,
                importance=importance,
                source="auto_extracted",
            )
            saved.append(rec)
        except Exception:
            # Never break chat flow if memory extraction encounters a duplicate or secret rejection
            continue
    return saved
