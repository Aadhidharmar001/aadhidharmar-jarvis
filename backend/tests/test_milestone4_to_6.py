from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.agents.specialists import route_specialist
from app.agents.supervisor import parse_supervisor_json
from app.core.config import Settings
from app.main import create_app
from tests.conftest import FakeLLMProvider


def test_specialist_routing() -> None:
    assert route_specialist("Check CPU telemetry and open windows").name == "computer"
    assert route_specialist("Run python script to calculate prime numbers").name == "coding"
    assert route_specialist("Search the web and ingest my PDF document").name == "research"
    assert route_specialist("Remind me tomorrow and check my Gmail calendar").name == "assistant"
    assert route_specialist("Hello there").name == "general"


@pytest.mark.asyncio
async def test_milestone4_to_6_endpoints_reminders_scheduler_and_briefing(test_client) -> None:
    client, app, _ = test_client

    health = (await client.get("/api/health")).json()
    assert health["milestone"] == 6
    assert health["version"] == "1.0.0"

    tool_names = {t["name"] for t in (await client.get("/api/tools")).json()}
    for expected in {
        "create_reminder",
        "list_reminders",
        "complete_reminder",
        "generate_daily_briefing",
        "list_gmail_messages",
        "send_gmail_message",
        "list_calendar_events",
        "create_calendar_event",
    }:
        assert expected in tool_names

    # Specialists list & routing via /api/chat
    specs = (await client.get("/api/specialists")).json()
    assert {s["name"] for s in specs} >= {"research", "coding", "computer", "assistant", "general"}

    chat = await client.post("/api/chat", json={"message": "Check system health"})
    assert chat.status_code == 200
    assert chat.json()["specialist"] == "computer"

    # Create a due reminder (1 minute in the past) + a daily recurring due reminder
    past_due = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    r_once = (
        await client.post(
            "/api/reminders",
            json={"title": "Check Arc Reactor", "notes": "Verify output", "due_at": past_due, "recurrence": "none"},
        )
    ).json()
    r_daily = (
        await client.post(
            "/api/reminders",
            json={"title": "Morning Sync", "due_at": past_due, "recurrence": "daily"},
        )
    ).json()

    # Run scheduler tick deterministically
    tick_res = await app.state.jarvis.scheduler.tick()
    assert tick_res["triggered_reminders"] == 2

    # Notifications were generated
    unread = (await client.get("/api/notifications", params={"unread_only": True})).json()
    assert len(unread) >= 2
    assert any("Check Arc Reactor" in n["title"] for n in unread)

    # Mark first notification read
    mark = await client.post(f"/api/notifications/{unread[0]['id']}/read")
    assert mark.status_code == 200

    # Check reminder statuses: 'none' became triggered, 'daily' rescheduled to pending
    all_rems = {r["id"]: r for r in (await client.get("/api/reminders")).json()}
    assert all_rems[r_once["id"]]["status"] == "triggered"
    assert all_rems[r_daily["id"]]["status"] == "pending"

    # Complete & delete reminder
    comp = await client.post(f"/api/reminders/{r_once['id']}/complete")
    assert comp.status_code == 200
    assert comp.json()["status"] == "completed"
    assert (await client.delete(f"/api/reminders/{r_once['id']}")).status_code == 200

    # Daily Briefing endpoint
    briefing = await client.get("/api/briefing")
    assert briefing.status_code == 200
    bdata = briefing.json()
    assert "JARVIS Tactical Briefing" in bdata["summary"]
    assert "cpu_percent" in bdata["telemetry"]
    assert bdata["google_workspace_connected"] is False

    # Scheduled automations create + run now
    job = (
        await client.post(
            "/api/automations",
            json={"name": "Morning Briefing", "job_type": "daily_briefing", "interval_minutes": 1440},
        )
    ).json()
    run_res = await client.post(f"/api/automations/{job['id']}/run")
    assert run_res.status_code == 200
    assert "JARVIS Tactical Briefing" in run_res.json()["summary"]
    assert (await client.delete(f"/api/automations/{job['id']}")).status_code == 200


@pytest.mark.asyncio
async def test_remote_access_hardening_and_google_approval_gates(tmp_path: Path) -> None:
    approved_dir = tmp_path / "docs"
    approved_dir.mkdir()

    # 1) Non-loopback host WITHOUT JARVIS_API_TOKEN must be rejected (403)
    insecure_settings = Settings(
        JARVIS_HOST="0.0.0.0",
        JARVIS_API_TOKEN="",
        APPROVED_DIRECTORIES=str(approved_dir),
        DATABASE_PATH=str(tmp_path / "insecure.db"),
        ENABLE_BACKGROUND_SCHEDULER=False,
    )
    app_insecure = create_app(settings_override=insecure_settings, llm_override=FakeLLMProvider())
    async with app_insecure.router.lifespan_context(app_insecure):
        async with AsyncClient(transport=ASGITransport(app=app_insecure), base_url="http://test") as client:
            resp = await client.get("/api/tools")
            assert resp.status_code == 403

    # 2) Token-protected remote mode enforces Bearer auth
    secure_settings = Settings(
        JARVIS_HOST="0.0.0.0",
        JARVIS_API_TOKEN="stark-industries-token-123",
        APPROVED_DIRECTORIES=str(approved_dir),
        DATABASE_PATH=str(tmp_path / "secure.db"),
        ENABLE_BACKGROUND_SCHEDULER=False,
    )
    app_secure = create_app(settings_override=secure_settings, llm_override=FakeLLMProvider())
    async with app_secure.router.lifespan_context(app_secure):
        async with AsyncClient(transport=ASGITransport(app=app_secure), base_url="http://test") as client:
            unauth = await client.get("/api/tools")
            assert unauth.status_code == 401

            auth = await client.get(
                "/api/tools",
                headers={"Authorization": "Bearer stark-industries-token-123"},
            )
            assert auth.status_code == 200
            tools_by_name = {t["name"]: t for t in auth.json()}
            # Verify Google write tools remain Level 2 approval-gated
            assert tools_by_name["send_gmail_message"]["permission_level"] == 2
            assert tools_by_name["create_calendar_event"]["permission_level"] == 2
            assert tools_by_name["list_gmail_messages"]["permission_level"] == 1
            assert tools_by_name["list_calendar_events"]["permission_level"] == 1


@pytest.mark.asyncio
async def test_explainable_approvals_json_repair_audit_and_proactive_alerts(test_client) -> None:
    client, app, _ = test_client

    # 1) Trailing comma & markdown-fenced JSON repair for local LLMs
    repaired = parse_supervisor_json(
        '```json\n{"action": "call_tool", "plan": ["Step 1",], "tool_name": "get_system_health", "arguments": {},}\n```'
    )
    assert repaired["action"] == "call_tool"
    assert repaired["tool_name"] == "get_system_health"

    # 2) Approval reason preserves the LLM's decision explanation & audit logs capture it
    chat = await client.post("/api/chat", json={"message": "Write note"})
    assert chat.status_code == 200
    cdata = chat.json()
    assert cdata["pending_approval"]["reason"] == "User asked to create a note."

    audit = (await client.get("/api/audit")).json()
    assert any(
        a["tool_name"] == "write_approved_file" and a["decision"] == "approval_required"
        for a in audit
    )

    # 3) Proactive system health alerts & cooldown
    emitted = await app.state.jarvis.scheduler.check_system_alerts(
        telemetry_override={
            "ram_percent": 95.2,
            "ram_used_gb": 15.2,
            "ram_total_gb": 16.0,
            "battery_percent": 11.0,
            "power_plugged": False,
        }
    )
    assert emitted == 2
    # Second check within cooldown emits 0 duplicate alerts
    emitted_again = await app.state.jarvis.scheduler.check_system_alerts(
        telemetry_override={
            "ram_percent": 96.0,
            "ram_used_gb": 15.3,
            "ram_total_gb": 16.0,
            "battery_percent": 10.0,
            "power_plugged": False,
        }
    )
    assert emitted_again == 0

    alerts = (await client.get("/api/notifications", params={"unread_only": True})).json()
    assert any("High Memory Usage" in n["title"] for n in alerts)
    assert any("Low Battery Alert" in n["title"] for n in alerts)


@pytest.mark.asyncio
async def test_ollama_timeout_error_and_separate_read_write_rate_limits(
    tmp_path: Path, monkeypatch
) -> None:
    import httpx
    from app.core.exceptions import LLMProviderError
    from app.services.llm_provider import OllamaProvider

    async def _raise_timeout(*args, **kwargs):
        raise httpx.ReadTimeout("")

    monkeypatch.setattr(httpx.AsyncClient, "post", _raise_timeout)
    provider = OllamaProvider("http://localhost:11434", "llama3.2", timeout=15)
    with pytest.raises(LLMProviderError, match="timed out after 15s"):
        await provider.generate([{"role": "user", "content": "hi"}])
    monkeypatch.undo()

    # Verify read polling does not block write endpoints under rate limit
    approved_dir = tmp_path / "docs"
    approved_dir.mkdir()
    settings = Settings(
        APPROVED_DIRECTORIES=str(approved_dir),
        DATABASE_PATH=str(tmp_path / "rl.db"),
        RATE_LIMIT_REQUESTS_PER_MINUTE=5,
        ENABLE_BACKGROUND_SCHEDULER=False,
    )
    app = create_app(settings_override=settings, llm_override=FakeLLMProvider())
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            for _ in range(10):
                assert (await client.get("/api/health")).status_code == 200
            chat = await client.post("/api/chat", json={"message": "Hello"})
            assert chat.status_code == 200
