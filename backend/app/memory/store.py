from __future__ import annotations

from typing import List, Optional

from app.core.exceptions import SecurityViolationError
from app.database.sqlite import SQLiteDatabase
from app.memory.embeddings import EmbeddingService
from app.models.schemas import MemoryCategory, MemoryRecord
from app.security.validation import contains_secret


class MemoryStore:
    """Personal semantic vector memory service with secret filtering and duplicate prevention."""

    def __init__(
        self,
        db: SQLiteDatabase,
        embedder: Optional[EmbeddingService] = None,
    ) -> None:
        self.db = db
        self.embedder = embedder

    async def remember(
        self,
        category: MemoryCategory,
        content: str,
        importance: int = 5,
        expires_at: Optional[str] = None,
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

        return await self.db.add_memory(
            category=category,
            content=cleaned,
            importance=importance,
            expires_at=expires_at,
            embedding=embedding,
        )

    async def recall(self, query: Optional[str] = None, limit: int = 20) -> List[MemoryRecord]:
        q = (query or "").strip()
        if not q or self.embedder is None:
            return await self.db.list_memories(query=q or None, limit=limit)

        rows = await self.db.list_memories_with_embeddings(limit=200)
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

    async def forget(self, memory_id: str) -> bool:
        return await self.db.delete_memory(memory_id)

    async def format_context_block(self, query: Optional[str] = None, limit: int = 8) -> str:
        items = await self.recall(query=query, limit=limit)
        if not items:
            return "No stored personal memories yet."
        lines = [f"- [{m.category.value}] (importance={m.importance}) {m.content}" for m in items]
        return "\n".join(lines)
