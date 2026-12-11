from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Dict, List, Optional

from app.core.config import Settings
from app.core.exceptions import ToolExecutionError
from app.core.logging import redact_secrets
from app.database.sqlite import SQLiteDatabase
from app.memory.embeddings import EmbeddingService
from app.models.schemas import DocumentRecord, KnowledgeMatch
from app.security.validation import validate_approved_path

SUPPORTED_EXTENSIONS = {
    ".txt",
    ".md",
    ".py",
    ".json",
    ".yaml",
    ".yml",
    ".csv",
    ".log",
    ".html",
    ".pdf",
}

SKIP_DIR_NAMES = {"_sandbox", "_screenshots", "__pycache__", ".git"}


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    """Split text into overlapping, boundary-aware chunks."""
    cleaned = re.sub(r"\r\n?", "\n", text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    step_floor = max(100, chunk_size - max(0, overlap))
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            # Prefer breaking on paragraph or sentence/line boundary
            for sep in ("\n\n", "\n", ". ", " "):
                pos = cleaned.rfind(sep, start + step_floor // 2, end)
                if pos > start:
                    end = pos + len(sep)
                    break
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return chunks


def extract_text_from_file(path: Path) -> str:
    """Extract readable text from supported text or PDF files."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pages = [(p.extract_text() or "").strip() for p in reader.pages]
            return "\n\n".join(p for p in pages if p)
        except Exception as exc:
            raise ToolExecutionError(f"Failed to parse PDF '{path.name}': {exc}") from exc

    if ext == ".html":
        raw = path.read_text(encoding="utf-8", errors="replace")
        try:
            from bs4 import BeautifulSoup

            return BeautifulSoup(raw, "lxml").get_text(separator="\n")
        except Exception:
            return re.sub(r"<[^>]+>", " ", raw)

    return path.read_text(encoding="utf-8", errors="replace")


class DocumentRAGService:
    """Document ingestion, chunking, vector indexing, and semantic retrieval."""

    def __init__(
        self,
        *,
        db: SQLiteDatabase,
        settings: Settings,
        embedder: EmbeddingService,
    ) -> None:
        self.db = db
        self.settings = settings
        self.embedder = embedder

    async def ingest_file(self, raw_path: str) -> Dict[str, object]:
        approved = self.settings.resolved_approved_directories()
        target = validate_approved_path(raw_path, approved)
        if not target.is_file():
            raise ToolExecutionError(f"File not found: {raw_path}")
        if target.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ToolExecutionError(
                f"Unsupported file type '{target.suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )

        raw_bytes = target.read_bytes()
        file_hash = hashlib.sha256(raw_bytes).hexdigest()
        existing = await self.db.get_document_by_path(str(target))
        if (
            existing
            and existing.file_hash == file_hash
            and existing.embedding_model == self.embedder.model_id
        ):
            return {"status": "unchanged", "document": existing}

        text = extract_text_from_file(target)
        text = redact_secrets(text)
        pieces = chunk_text(
            text,
            chunk_size=self.settings.rag_chunk_size,
            overlap=self.settings.rag_chunk_overlap,
        )
        if not pieces:
            raise ToolExecutionError(f"No extractable text found in '{target.name}'.")

        chunk_records = []
        used_model = self.embedder.model_id
        for piece in pieces:
            vec, used_model = await self.embedder.embed_text(piece)
            chunk_records.append(
                {
                    "content": piece,
                    "embedding": vec,
                    "token_estimate": max(1, len(piece.split())),
                }
            )

        doc = await self.db.upsert_document_with_chunks(
            file_path=str(target),
            file_name=target.name,
            file_hash=file_hash,
            file_size=len(raw_bytes),
            embedding_model=used_model,
            chunks=chunk_records,
        )
        return {"status": "indexed", "document": doc}

    async def ingest_directory(self, subdirectory: str = "") -> Dict[str, object]:
        approved = self.settings.resolved_approved_directories()
        for d in approved:
            d.mkdir(parents=True, exist_ok=True)

        roots = [validate_approved_path(subdirectory, approved)] if subdirectory.strip() else approved
        indexed: List[DocumentRecord] = []
        unchanged = 0
        skipped: List[str] = []

        for root in roots:
            if not root.exists():
                continue
            files = [root] if root.is_file() else sorted(root.rglob("*"))
            for item in files:
                if not item.is_file():
                    continue
                if any(part in SKIP_DIR_NAMES or part.startswith(".") for part in item.relative_to(root).parts[:-1]):
                    continue
                if item.name.startswith(".") or item.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                try:
                    res = await self.ingest_file(str(item))
                    if res["status"] == "indexed":
                        indexed.append(res["document"])  # type: ignore[arg-type]
                    else:
                        unchanged += 1
                except Exception as exc:
                    skipped.append(f"{item.name}: {exc}")

        return {
            "indexed_count": len(indexed),
            "unchanged_count": unchanged,
            "skipped": skipped,
            "indexed_files": [d.file_name for d in indexed],
        }

    async def search(self, query: str, top_k: int = 5) -> List[KnowledgeMatch]:
        rows = await self.db.list_all_chunks_with_docs()
        if not rows:
            return []

        q_vec, q_model = await self.embedder.embed_text(query)
        scored: List[KnowledgeMatch] = []
        for r in rows:
            # Re-embed on the fly if stored with a different embedding dimension/model
            target_vec = r["embedding"]
            if len(target_vec) != len(q_vec):
                target_vec, _ = await self.embedder.embed_text(r["content"])
            score = self.embedder.hybrid_score(
                query=query,
                query_vec=q_vec,
                target_text=r["content"],
                target_vec=target_vec,
            )
            if score <= 0.0:
                continue
            scored.append(
                KnowledgeMatch(
                    chunk_id=r["chunk_id"],
                    document_id=r["document_id"],
                    file_name=r["file_name"],
                    file_path=r["file_path"],
                    chunk_index=r["chunk_index"],
                    score=score,
                    content=r["content"],
                )
            )

        scored.sort(key=lambda m: m.score, reverse=True)
        return scored[:top_k]

    async def format_context_block(self, query: str, top_k: int = 3) -> str:
        matches = await self.search(query=query, top_k=top_k)
        if not matches:
            return ""
        lines = [
            f"- [{m.file_name} #{m.chunk_index} | score={m.score}] {m.content[:500]}"
            for m in matches
            if m.score >= 0.12
        ]
        return "\n".join(lines)
