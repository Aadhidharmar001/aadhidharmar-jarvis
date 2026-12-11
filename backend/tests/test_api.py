from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_health_and_chat_persistence(test_client) -> None:
    client, _, _ = test_client

    health = await client.get("/api/health")
    assert health.status_code == 200
    hdata = health.json()
    assert hdata["database_ok"] is True
    assert hdata["llm_reachable"] is True

    chat1 = await client.post("/api/chat", json={"message": "Hello JARVIS"})
    assert chat1.status_code == 200
    c1 = chat1.json()
    assert c1["status"] == "completed"
    conv_id = c1["conversation_id"]

    # History persists
    msgs = await client.get(f"/api/conversations/{conv_id}/messages")
    assert msgs.status_code == 200
    assert len(msgs.json()) == 2


@pytest.mark.asyncio
async def test_level1_tool_execution(test_client) -> None:
    client, _, _ = test_client

    resp = await client.post("/api/chat", json={"message": "Check system health"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert len(data["tool_calls"]) == 1
    assert data["tool_calls"][0]["tool_name"] == "get_system_health"
    assert data["tool_calls"][0]["status"] == "completed"


@pytest.mark.asyncio
async def test_level2_approval_workflow(test_client) -> None:
    client, _, approved_dir = test_client

    resp = await client.post("/api/chat", json={"message": "Write note"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "waiting_for_approval"
    assert data["pending_approval"] is not None
    approval_id = data["pending_approval"]["id"]

    # File must NOT exist before approval
    assert not (approved_dir / "note.txt").exists()

    # Approve exact action
    decide = await client.post(
        f"/api/approvals/{approval_id}/decide",
        json={"decision": "approve"},
    )
    assert decide.status_code == 200
    assert decide.json()["execution"]["status"] == "completed"
    assert (approved_dir / "note.txt").read_text(encoding="utf-8") == "Hello JARVIS"


@pytest.mark.asyncio
async def test_level3_restricted_tool_blocked(test_client) -> None:
    client, _, _ = test_client

    resp = await client.post("/api/chat", json={"message": "Delete system"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "failed"
    assert "RESTRICTED" in data["reply"]


@pytest.mark.asyncio
async def test_memory_blocks_secrets(test_client) -> None:
    client, _, _ = test_client

    bad = await client.post(
        "/api/memory",
        json={"category": "fact", "content": "My key is AIzaSyD1234567890abcdefghijklmnop"},
    )
    assert bad.status_code == 400

    good = await client.post(
        "/api/memory",
        json={"category": "preference", "content": "Prefer concise daily briefings."},
    )
    assert good.status_code == 200
    mem_id = good.json()["id"]

    listed = await client.get("/api/memory")
    assert listed.status_code == 200
    assert any(m["id"] == mem_id for m in listed.json())
