from __future__ import annotations

from pathlib import Path

import pytest

from app.memory.embeddings import cosine_similarity, local_hash_embed
from app.memory.extractor import extract_memory_candidates
from app.memory.rag import chunk_text


def test_embeddings_and_chunking() -> None:
    v1 = local_hash_embed("Arc reactor fusion core telemetry output")
    v2 = local_hash_embed("Arc reactor telemetry and fusion output")
    v3 = local_hash_embed("Banana smoothie recipe with almond milk")

    assert len(v1) == 256
    assert cosine_similarity(v1, v2) > cosine_similarity(v1, v3)

    long_text = "\n\n".join(
        f"Paragraph {i}: JARVIS autonomous diagnostics and telemetry report."
        for i in range(30)
    )
    chunks = chunk_text(long_text, chunk_size=300, overlap=60)
    assert len(chunks) > 2
    assert all(len(c) <= 320 for c in chunks)


def test_auto_memory_extractor_filters_secrets() -> None:
    good = extract_memory_candidates(
        "My name is Tony Stark and I prefer concise tactical briefings."
    )
    assert len(good) >= 2
    assert any("Tony Stark" in c[1] for c in good)

    # Secrets must never be extracted
    bad = extract_memory_candidates("Remember that my api_key=sk-supersecret1234567890")
    assert bad == []


@pytest.mark.asyncio
async def test_milestone3_health_tools_and_rag_lifecycle(test_client) -> None:
    client, app, approved_dir = test_client

    health = (await client.get("/api/health")).json()
    assert health["milestone"] >= 3

    tool_names = {t["name"] for t in (await client.get("/api/tools")).json()}
    for expected in {
        "ingest_documents",
        "search_knowledge_base",
        "list_knowledge_documents",
        "remember_memory",
    }:
        assert expected in tool_names

    # Create approved documents (one containing a secret that must be redacted)
    (approved_dir / "suit_specs.md").write_text(
        "# Mark VII Specs\n\n"
        "The Mark VII suit uses a gold-titanium alloy exoshell and an arc reactor "
        "producing 3 gigajoules per second.\n"
        "api_key=sk-1234567890abcdef12345\n",
        encoding="utf-8",
    )
    (approved_dir / "grocery.txt").write_text(
        "Buy milk, eggs, and coffee beans.", encoding="utf-8"
    )

    # 1) Ingest approved directory
    ingest1 = await client.post("/api/knowledge/ingest", json={"path": ""})
    assert ingest1.status_code == 200
    d1 = ingest1.json()
    assert d1["indexed_count"] == 2

    # 2) Second ingest skips unchanged files
    ingest2 = await client.post("/api/knowledge/ingest", json={"path": ""})
    assert ingest2.status_code == 200
    d2 = ingest2.json()
    assert d2["indexed_count"] == 0
    assert d2["unchanged_count"] == 2

    # 3) Upload endpoint indexes a new document
    upload = await client.post(
        "/api/knowledge/upload",
        json={
            "filename": "briefing_notes.md",
            "content_text": "Flight ceiling test reached 85000 feet without icing.",
        },
    )
    assert upload.status_code == 200
    assert upload.json()["document"]["file_name"] == "briefing_notes.md"

    # 4) Semantic RAG search ranks suit_specs.md highest and redacts secrets
    search = await client.post(
        "/api/knowledge/search",
        json={"query": "What alloy and arc reactor power does Mark VII use?", "top_k": 3},
    )
    assert search.status_code == 200
    matches = search.json()
    assert len(matches) >= 1
    assert matches[0]["file_name"] == "suit_specs.md"
    assert "sk-1234567890abcdef12345" not in matches[0]["content"]
    assert "[REDACTED]" in matches[0]["content"]

    # 5) RAG context is automatically injected into LangGraph supervisor prompt
    fake_llm = app.state.jarvis._llm_override
    chat = await client.post(
        "/api/chat",
        json={"message": "Tell me about Mark VII gold-titanium alloy and arc reactor"},
    )
    assert chat.status_code == 200
    last_system_prompt = fake_llm.calls[-1][0]["content"]
    assert "Relevant indexed document excerpts (RAG):" in last_system_prompt
    assert "suit_specs.md" in last_system_prompt

    # 6) Path traversal blocked
    traversal = await client.post(
        "/api/knowledge/ingest", json={"path": "../../Windows/win.ini"}
    )
    assert traversal.status_code == 403

    # 7) Delete document
    docs = (await client.get("/api/knowledge")).json()
    assert len(docs) == 3
    del_resp = await client.delete(f"/api/knowledge/{docs[0]['id']}")
    assert del_resp.status_code == 200
    assert len((await client.get("/api/knowledge")).json()) == 2


@pytest.mark.asyncio
async def test_auto_memory_extraction_and_semantic_recall(test_client) -> None:
    client, _, _ = test_client

    # Chat statement triggers automatic preference/fact extraction
    chat = await client.post(
        "/api/chat",
        json={"message": "I prefer concise tactical status reports every morning."},
    )
    assert chat.status_code == 200

    # Secret in chat must NOT be stored in memory
    await client.post(
        "/api/chat",
        json={"message": "Remember that my secret key is AIzaSyD1234567890abcdefghijklmnop"},
    )

    memories = (await client.get("/api/memory")).json()
    assert any("concise tactical status reports" in m["content"] for m in memories)
    assert not any("AIzaSyD1234567890" in m["content"] for m in memories)

    # Semantic memory search returns relevant entry first
    await client.post(
        "/api/memory",
        json={"category": "fact", "content": "My dog's name is Pixel."},
    )
    recalled = (
        await client.get("/api/memory", params={"q": "morning tactical reports"})
    ).json()
    assert len(recalled) >= 1
    assert "tactical status reports" in recalled[0]["content"]
