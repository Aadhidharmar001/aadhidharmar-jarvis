from __future__ import annotations

import re
from typing import TYPE_CHECKING, List, Optional

from app.core.exceptions import SecurityViolationError
from app.database.sqlite import SQLiteDatabase
from app.memory.embeddings import EmbeddingService
from app.models.schemas import MemoryCategory, MemoryRecord
from app.security.validation import contains_secret

if TYPE_CHECKING:
    from app.security.audit import AuditLogger


_SLOT_PATTERNS = (
    ("identity:name", re.compile(r"\b(?:my\s+name\s+is|call\s+me)\s+(.+)$", re.IGNORECASE)),
    ("active:project", re.compile(r"\b(?:my\s+project\s+is|i\s+am\s+working\s+on|i'm\s+working\s+on)\s+(.+)$", re.IGNORECASE)),
    ("instruction:language", re.compile(r"\balways\s+(?:respond|reply|answer)\s+in\s+(.+)$", re.IGNORECASE)),
)
_FAV_RE = re.compile(r"\bmy\s+favorite\s+([a-z0-9_ ]{2,30}?)\s+is\s+(.+)$", re.IGNORECASE)
_ATTR_RE = re.compile(r"\bmy\s+([a-z0-9_ ]{2,30}?)\s+is\s+(.+)$", re.IGNORECASE)
_PREF_RE = re.compile(r"^(?:i\s+(?:always\s+)?prefer|prefer|use)\s+(.+)$", re.IGNORECASE)


def _extract_memory_slot(category: MemoryCategory, content: str) -> Optional[str]:
    """Identify a deterministic attribute/preference slot for safe conflict detection."""
    text = re.sub(r"\s+", " ", content).strip().rstrip(".")
    for slot, pattern in _SLOT_PATTERNS:
        if pattern.search(text):
            return slot
    fav = _FAV_RE.search(text)
    if fav:
        return f"favorite:{fav.group(1).strip().lower()}"
    attr = _ATTR_RE.search(text)
    if attr:
        key = attr.group(1).strip().lower()
        if key not in {"friend", "brother", "sister", "goal", "note"}:
            return f"attr:{key}"
    if category in (MemoryCategory.PREFERENCE, MemoryCategory.INSTRUCTION):
        pref = _PREF_RE.search(text)
        if pref:
            words = re.findall(r"[a-z0-9]+", pref.group(1).lower())
            if len(words) >= 2:
                return f"pref_tail:{words[-1]}"
    return None


class MemoryStore:
    """Personal semantic vector memory service with conflict governance, expiration, and provenance."""

    def __init__(
        self,
        db: SQLiteDatabase,
        embedder: Optional[EmbeddingService] = None,
        audit: Optional["AuditLogger"] = None,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.audit = audit

    async def prune_expired(self) -> int:
        pruned = await self.db.prune_expired_memories()
        if pruned > 0 and self.audit is not None:
            await self.audit.log(
                actor="system",
                action="memory_prune_expired",
                decision="allowed",
                outcome="expired",
                details=f"Expired {pruned} memory record(s) past expires_at.",
            )
        return pruned

    async def remember(
        self,
        category: MemoryCategory,
        content: str,
        importance: int = 5,
        expires_at: Optional[str] = None,
        source: str = "user",
        detect_conflicts: bool = True,
    ) -> MemoryRecord:
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Memory content cannot be empty.")
        if contains_secret(cleaned):
            raise SecurityViolationError(
                "Refusing to store potential secret, API key, or password in personal memory."
            )
        embedding: Optional[List[float]] = None
        if self.embedder is not None:
            embedding, _ = await self.embedder.embed_text(cleaned)

        slot = _extract_memory_slot(category, cleaned) if detect_conflicts else None
        existing_active: List[MemoryRecord] = []
        if slot is not None:
            existing_active = await self.db.list_memories(limit=200, include_inactive=False)

        record = await self.db.add_memory(
            category=category,
            content=cleaned,
            importance=importance,
            expires_at=expires_at,
            embedding=embedding,
            source=source,
        )

        if slot is not None:
            for old in existing_active:
                if old.id == record.id or old.content.strip().lower() == cleaned.lower():
                    continue
                if old.category != category and not slot.startswith(("identity:", "active:", "attr:")):
                    continue
                old_slot = _extract_memory_slot(old.category, old.content)
                if old_slot == slot:
                    note = (
                        f"Conflicting {slot} updated by {source} memory {record.id}: "
                        f"'{cleaned[:120]}'"
                    )
                    await self.db.mark_memory_superseded(
                        old.id,
                        superseded_by=record.id,
                        conflict_note=note,
                    )
                    if self.audit is not None:
                        await self.audit.log(
                            actor=source,
                            action="memory_conflict_superseded",
                            decision="allowed",
                            outcome="superseded",
                            details=(
                                f"Memory {old.id} ('{old.content[:80]}') marked superseded by "
                                f"{record.id} ('{cleaned[:80]}') on slot {slot}."
                            ),
                        )

        return record

    async def recall(
        self,
        query: Optional[str] = None,
        limit: int = 20,
        *,
        include_inactive: bool = False,
    ) -> List[MemoryRecord]:
        await self.prune_expired()
        q = (query or "").strip()
        if not q or self.embedder is None:
            return await self.db.list_memories(
                query=q or None,
                limit=limit,
                include_inactive=include_inactive,
            )

        rows = await self.db.list_memories_with_embeddings(
            limit=200,
            include_inactive=include_inactive,
        )
        if not rows:
            return []

        q_vec, _ = await self.embedder.embed_text(q)
        q_lower = q.lower()
        scored: List[tuple[float, MemoryRecord]] = []

        for rec, emb in rows:
            target_vec = emb
            if target_vec is None or len(target_vec) != len(q_vec):
                target_vec, _ = await self.embedder.embed_text(rec.content)
                if emb is None:
                    await self.db.update_memory_embedding(rec.id, target_vec)

            sim = self.embedder.hybrid_score(
                query=q,
                query_vec=q_vec,
                target_text=rec.content,
                target_vec=target_vec,
            )
            substr_bonus = 0.25 if q_lower in rec.content.lower() else 0.0
            imp_bonus = 0.015 * rec.importance
            total = sim + substr_bonus + imp_bonus
            scored.append((total, rec))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [rec for _, rec in scored[:limit]]

    async def restore(self, memory_id: str) -> Optional[MemoryRecord]:
        return await self.db.restore_memory(memory_id)

    async def forget(self, memory_id: str) -> bool:
        return await self.db.delete_memory(memory_id)

    async def format_context_block(self, query: Optional[str] = None, limit: int = 8) -> str:
        items = await self.recall(query=query, limit=limit)
        if not items:
            return "No stored personal memories yet."
        lines = [f"- [{m.category.value}] (importance={m.importance}) {m.content}" for m in items]
        return "\n".join(lines)
