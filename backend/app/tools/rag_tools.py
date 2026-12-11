from __future__ import annotations

import json
from typing import Optional

from pydantic import BaseModel, Field, field_validator

from app.memory.rag import DocumentRAGService
from app.memory.store import MemoryStore
from app.models.schemas import MemoryCategory, PermissionLevel
from app.tools.registry import RegisteredTool, ToolRegistry


class IngestDocumentsInput(BaseModel):
    path: str = Field(
        default="",
        max_length=500,
        description="Optional file or subdirectory inside approved directories. Leave empty to index all approved documents.",
    )


class SearchKnowledgeInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=500, description="Natural language search query.")
    top_k: int = Field(default=5, ge=1, le=15)


class EmptyRagInput(BaseModel):
    pass


class RememberMemoryInput(BaseModel):
    category: MemoryCategory = Field(default=MemoryCategory.FACT)
    content: str = Field(..., min_length=3, max_length=1000, description="Fact, preference, project, or instruction to remember.")
    importance: int = Field(default=6, ge=1, le=10)

    @field_validator("category", mode="before")
    @classmethod
    def _normalize_category(cls, v: object) -> MemoryCategory:
        if isinstance(v, MemoryCategory):
            return v
        raw = str(v or "").strip().lower()
        for member in MemoryCategory:
            if raw == member.value:
                return member
        if "prefer" in raw or "like" in raw:
            return MemoryCategory.PREFERENCE
        if "proj" in raw:
            return MemoryCategory.PROJECT
        if "instruct" in raw or "rule" in raw:
            return MemoryCategory.INSTRUCTION
        return MemoryCategory.FACT


def register_rag_tools(
    registry: ToolRegistry,
    rag_service: DocumentRAGService,
    memory_store: MemoryStore,
    timeout_seconds: int = 25,
) -> None:
    """Register Milestone 3 Vector RAG and semantic memory tools."""

    async def handle_ingest(args: IngestDocumentsInput) -> str:
        target = args.path.strip()
        if target:
            approved = rag_service.settings.resolved_approved_directories()
            from app.security.validation import validate_approved_path

            resolved = validate_approved_path(target, approved)
            if resolved.is_file():
                res = await rag_service.ingest_file(str(resolved))
                doc = res["document"]
                return json.dumps(
                    {
                        "status": res["status"],
                        "file_name": doc.file_name,
                        "chunk_count": doc.chunk_count,
                        "embedding_model": doc.embedding_model,
                    },
                    indent=2,
                )
        res = await rag_service.ingest_directory(target)
        return json.dumps(res, indent=2)

    async def handle_search_kb(args: SearchKnowledgeInput) -> str:
        matches = await rag_service.search(query=args.query, top_k=args.top_k)
        if not matches:
            return "No matching excerpts found in the indexed knowledge base."
        return json.dumps([m.model_dump() for m in matches], indent=2)

    async def handle_list_docs(_: EmptyRagInput) -> str:
        docs = await rag_service.db.list_documents(limit=100)
        if not docs:
            return "No documents indexed in the knowledge base yet."
        return json.dumps(
            [
                {
                    "id": d.id,
                    "file_name": d.file_name,
                    "chunk_count": d.chunk_count,
                    "embedding_model": d.embedding_model,
                    "updated_at": d.updated_at,
                }
                for d in docs
            ],
            indent=2,
        )

    async def handle_remember(args: RememberMemoryInput) -> str:
        rec = await memory_store.remember(
            category=args.category,
            content=args.content,
            importance=args.importance,
        )
        return json.dumps(
            {
                "saved": True,
                "id": rec.id,
                "category": rec.category.value,
                "content": rec.content,
            },
            indent=2,
        )

    registry.register(
        RegisteredTool(
            name="ingest_documents",
            description="Ingest and vector-index approved files (TXT, MD, PDF, PY, JSON, CSV) into JARVIS knowledge base.",
            input_model=IngestDocumentsInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=max(timeout_seconds, 30),
            handler=handle_ingest,
        )
    )
    registry.register(
        RegisteredTool(
            name="search_knowledge_base",
            description="Search indexed personal documents using vector + keyword RAG retrieval.",
            input_model=SearchKnowledgeInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout_seconds,
            handler=handle_search_kb,
        )
    )
    registry.register(
        RegisteredTool(
            name="list_knowledge_documents",
            description="List all documents currently indexed in JARVIS knowledge base.",
            input_model=EmptyRagInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout_seconds,
            handler=handle_list_docs,
        )
    )
    registry.register(
        RegisteredTool(
            name="remember_memory",
            description="Store a durable user preference, project detail, instruction, or fact in long-term vector memory.",
            input_model=RememberMemoryInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout_seconds,
            handler=handle_remember,
        )
    )
