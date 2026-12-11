from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.core.exceptions import SecurityViolationError, ToolExecutionError
from app.memory.rag import SUPPORTED_EXTENSIONS
from app.models.schemas import (
    DocumentRecord,
    IngestRequest,
    KnowledgeMatch,
    KnowledgeSearchRequest,
)
from app.security.auth import require_auth
from app.security.validation import validate_approved_path
from app.services.container import JarvisContainer, get_container

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


class UploadDocumentRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=160)
    content_text: Optional[str] = Field(default=None, max_length=2_000_000)
    content_base64: Optional[str] = Field(default=None, max_length=12_000_000)


@router.get("", response_model=List[DocumentRecord])
async def list_documents(
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> List[DocumentRecord]:
    return await container.db.list_documents(limit=100)


@router.post("/ingest")
async def ingest_documents(
    payload: IngestRequest,
    actor: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> Dict[str, Any]:
    try:
        if payload.path.strip():
            approved = container.settings.resolved_approved_directories()
            resolved = validate_approved_path(payload.path.strip(), approved)
            if resolved.is_file():
                res = await container.rag_service.ingest_file(str(resolved))
                doc: DocumentRecord = res["document"]  # type: ignore[assignment]
                result: Dict[str, Any] = {
                    "indexed_count": 1 if res["status"] == "indexed" else 0,
                    "unchanged_count": 1 if res["status"] == "unchanged" else 0,
                    "indexed_files": [doc.file_name] if res["status"] == "indexed" else [],
                    "skipped": [],
                }
            else:
                result = await container.rag_service.ingest_directory(payload.path.strip())
        else:
            result = await container.rag_service.ingest_directory("")

        await container.audit.log(
            actor=actor,
            action="knowledge_ingest",
            decision="allowed",
            outcome="success",
            details=f"indexed={result.get('indexed_count', 0)}",
        )
        return result
    except SecurityViolationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ToolExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/upload")
async def upload_and_ingest(
    payload: UploadDocumentRequest,
    actor: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> Dict[str, Any]:
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(payload.filename).name)
    if not safe_name or Path(safe_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )
    if payload.content_text is None and payload.content_base64 is None:
        raise HTTPException(
            status_code=400, detail="Provide either content_text or content_base64."
        )

    approved = container.settings.resolved_approved_directories()
    try:
        target = validate_approved_path(f"uploads/{safe_name}", approved)
        target.parent.mkdir(parents=True, exist_ok=True)
        if payload.content_base64 is not None:
            raw_bytes = base64.b64decode(payload.content_base64, validate=True)
            target.write_bytes(raw_bytes)
        else:
            target.write_text(payload.content_text or "", encoding="utf-8")

        res = await container.rag_service.ingest_file(str(target))
        doc: DocumentRecord = res["document"]  # type: ignore[assignment]
        await container.audit.log(
            actor=actor,
            action="knowledge_upload",
            decision="allowed",
            outcome="success",
            details=f"file={safe_name}, chunks={doc.chunk_count}",
        )
        return {"status": res["status"], "document": doc.model_dump()}
    except SecurityViolationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Upload/ingest failed: {exc}") from exc


@router.post("/search", response_model=List[KnowledgeMatch])
async def search_knowledge(
    payload: KnowledgeSearchRequest,
    _: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> List[KnowledgeMatch]:
    return await container.rag_service.search(query=payload.query, top_k=payload.top_k)


@router.delete("/{document_id}")
async def delete_document(
    document_id: str,
    actor: str = Depends(require_auth),
    container: JarvisContainer = Depends(get_container),
) -> Dict[str, Any]:
    deleted = await container.db.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Indexed document not found.")
    await container.audit.log(
        actor=actor,
        action="knowledge_delete",
        decision="allowed",
        outcome="success",
        details=f"document_id={document_id}",
    )
    return {"deleted": True, "id": document_id}
