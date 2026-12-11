from __future__ import annotations

import ipaddress
import json
import re
import socket
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.exceptions import SecurityViolationError, ToolExecutionError
from app.models.schemas import PermissionLevel
from app.security.validation import validate_approved_path
from app.tools.registry import RegisteredTool, ToolRegistry


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_public_http_url(raw_url: str) -> str:
    """Ensure URL is a valid public http(s) URL and block SSRF / local file schemes."""
    url = (raw_url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise SecurityViolationError(
            f"Blocked URL scheme '{parsed.scheme or 'none'}': only http/https allowed."
        )
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise SecurityViolationError("URL must include a valid hostname.")

    if hostname in {"localhost", "0.0.0.0"} or hostname.endswith(".local"):
        raise SecurityViolationError(
            f"Access to local/internal host '{hostname}' is blocked."
        )

    # Direct IP literal check
    try:
        ip_literal = ipaddress.ip_address(hostname)
        if _is_disallowed_ip(ip_literal):
            raise SecurityViolationError(
                f"Access to private or loopback IP '{hostname}' is blocked."
            )
        return url
    except ValueError:
        pass

    # DNS resolution check (best-effort against SSRF to private ranges)
    try:
        infos = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        for info in infos:
            addr = info[4][0]
            ip_obj = ipaddress.ip_address(addr.split("%")[0])
            if _is_disallowed_ip(ip_obj):
                raise SecurityViolationError(
                    f"Hostname '{hostname}' resolves to restricted IP '{addr}'."
                )
    except SecurityViolationError:
        raise
    except socket.gaierror:
        # Let Playwright report network/DNS error if offline or invalid domain
        pass

    return url


def _safe_screenshot_name(raw_name: str, default_name: str = "capture.png") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", Path(raw_name or default_name).name)
    if not cleaned.lower().endswith(".png"):
        cleaned += ".png"
    return cleaned or default_name


async def _launch_browser(playwright_obj: Any, headless: bool) -> Any:
    """Launch Chromium, falling back to system Edge or Chrome if bundled binary is absent."""
    launch_errors: List[str] = []
    for kwargs in (
        {"headless": headless},
        {"headless": headless, "channel": "msedge"},
        {"headless": headless, "channel": "chrome"},
    ):
        try:
            return await playwright_obj.chromium.launch(**kwargs)
        except Exception as exc:
            launch_errors.append(str(exc))
    raise ToolExecutionError(
        "Unable to launch Playwright browser (tried chromium, msedge, chrome): "
        + " | ".join(launch_errors)
    )


class BrowserFetchInput(BaseModel):
    url: str = Field(..., min_length=8, max_length=2000, description="Public http(s) URL to inspect.")
    max_chars: int = Field(default=5000, ge=200, le=15000)


class BrowserScreenshotInput(BaseModel):
    url: str = Field(..., min_length=8, max_length=2000, description="Public http(s) URL to capture.")
    filename: str = Field(default="browser_capture.png", max_length=120)
    full_page: bool = Field(default=False)


class BrowserActionStep(BaseModel):
    type: Literal["click", "fill", "press", "wait_ms", "extract_text", "screenshot"]
    selector: Optional[str] = Field(default=None, max_length=300)
    value: Optional[str] = Field(default=None, max_length=2000)


class BrowserAutomateInput(BaseModel):
    url: str = Field(..., min_length=8, max_length=2000, description="Starting public http(s) URL.")
    actions: List[BrowserActionStep] = Field(..., min_length=1, max_length=15)


def register_browser_tools(
    registry: ToolRegistry,
    settings: Settings,
) -> None:
    """Register Milestone 2 Playwright browser automation tools."""
    if not settings.enable_browser_automation:
        return

    timeout_sec = settings.browser_timeout_seconds
    timeout_ms = timeout_sec * 1000
    headless = settings.browser_headless

    async def handle_browser_fetch(args: BrowserFetchInput) -> str:
        url = validate_public_http_url(args.url)
        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            browser = await _launch_browser(p, headless=headless)
            try:
                context = await browser.new_context()
                page = await context.new_page()
                page.set_default_timeout(timeout_ms)
                await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                title = await page.title()
                body_text = await page.evaluate(
                    "() => (document.body ? document.body.innerText : '')"
                )
                links = await page.evaluate(
                    """() => Array.from(document.querySelectorAll('a[href]'))
                        .slice(0, 15)
                        .map(a => ({text: (a.innerText || '').trim().slice(0, 80), href: a.href}))
                        .filter(l => l.href.startsWith('http'))"""
                )
                normalized = re.sub(r"\s+", " ", body_text or "").strip()
                payload = {
                    "url": page.url,
                    "title": title,
                    "text": normalized[: args.max_chars],
                    "links": links,
                }
                return json.dumps(payload, indent=2)
            finally:
                await browser.close()

    async def handle_browser_screenshot(args: BrowserScreenshotInput) -> str:
        url = validate_public_http_url(args.url)
        approved = settings.resolved_approved_directories()
        safe_name = _safe_screenshot_name(args.filename, "browser_capture.png")
        out_path = validate_approved_path(f"_screenshots/{safe_name}", approved)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            browser = await _launch_browser(p, headless=headless)
            try:
                context = await browser.new_context(viewport={"width": 1280, "height": 800})
                page = await context.new_page()
                page.set_default_timeout(timeout_ms)
                await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                await page.screenshot(path=str(out_path), full_page=args.full_page)
                title = await page.title()
                return json.dumps(
                    {
                        "url": page.url,
                        "title": title,
                        "screenshot_file": safe_name,
                        "saved_path": str(out_path),
                    },
                    indent=2,
                )
            finally:
                await browser.close()

    async def handle_browser_automate(args: BrowserAutomateInput) -> str:
        url = validate_public_http_url(args.url)
        approved = settings.resolved_approved_directories()

        from playwright.async_api import async_playwright

        step_logs: List[Dict[str, Any]] = []
        async with async_playwright() as p:
            browser = await _launch_browser(p, headless=headless)
            try:
                context = await browser.new_context(viewport={"width": 1280, "height": 800})
                page = await context.new_page()
                page.set_default_timeout(timeout_ms)
                await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)

                for idx, step in enumerate(args.actions, start=1):
                    if step.type == "wait_ms":
                        ms = min(max(int(step.value or "500"), 50), 10000)
                        await page.wait_for_timeout(ms)
                        step_logs.append({"step": idx, "action": "wait_ms", "ms": ms})
                    elif step.type == "click":
                        if not step.selector:
                            raise ToolExecutionError(f"Step {idx} 'click' requires selector.")
                        await page.click(step.selector, timeout=timeout_ms)
                        step_logs.append({"step": idx, "action": "click", "selector": step.selector})
                    elif step.type == "fill":
                        if not step.selector:
                            raise ToolExecutionError(f"Step {idx} 'fill' requires selector.")
                        await page.fill(step.selector, step.value or "", timeout=timeout_ms)
                        step_logs.append({"step": idx, "action": "fill", "selector": step.selector})
                    elif step.type == "press":
                        if not step.selector or not step.value:
                            raise ToolExecutionError(
                                f"Step {idx} 'press' requires selector and key value."
                            )
                        await page.press(step.selector, step.value, timeout=timeout_ms)
                        step_logs.append(
                            {"step": idx, "action": "press", "selector": step.selector, "key": step.value}
                        )
                    elif step.type == "extract_text":
                        if step.selector:
                            txt = await page.inner_text(step.selector, timeout=timeout_ms)
                        else:
                            txt = await page.evaluate(
                                "() => (document.body ? document.body.innerText : '')"
                            )
                        cleaned = re.sub(r"\s+", " ", txt or "").strip()[:3000]
                        step_logs.append({"step": idx, "action": "extract_text", "text": cleaned})
                    elif step.type == "screenshot":
                        safe_name = _safe_screenshot_name(step.value or f"step_{idx}.png")
                        out_path = validate_approved_path(f"_screenshots/{safe_name}", approved)
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        await page.screenshot(path=str(out_path))
                        step_logs.append(
                            {
                                "step": idx,
                                "action": "screenshot",
                                "screenshot_file": safe_name,
                                "saved_path": str(out_path),
                            }
                        )

                return json.dumps(
                    {
                        "final_url": page.url,
                        "title": await page.title(),
                        "steps": step_logs,
                    },
                    indent=2,
                )
            finally:
                await browser.close()

    registry.register(
        RegisteredTool(
            name="browser_fetch_page",
            description="Open a public http(s) webpage in headless Playwright and extract its title, text, and links.",
            input_model=BrowserFetchInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout_sec + 5,
            handler=handle_browser_fetch,
        )
    )
    registry.register(
        RegisteredTool(
            name="browser_screenshot",
            description="Capture a Playwright screenshot of a public http(s) webpage into approved _screenshots.",
            input_model=BrowserScreenshotInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout_sec + 5,
            handler=handle_browser_screenshot,
        )
    )
    registry.register(
        RegisteredTool(
            name="browser_automate",
            description=(
                "Run an interactive Playwright sequence (click, fill, press, wait_ms, extract_text, screenshot) "
                "on a public http(s) webpage. Requires human approval."
            ),
            input_model=BrowserAutomateInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout_sec + 15,
            handler=handle_browser_automate,
        )
    )
