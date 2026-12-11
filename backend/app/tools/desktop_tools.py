from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.exceptions import SecurityViolationError, ToolExecutionError
from app.models.schemas import PermissionLevel
from app.security.validation import validate_approved_path
from app.tools.registry import RegisteredTool, ToolRegistry

# Strict allowlist of desktop applications (no arbitrary shell commands)
ALLOWED_APPS: Dict[str, List[str]] = {
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "paint": ["mspaint.exe"],
    "explorer": ["explorer.exe"],
    "edge": [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ],
    "chrome": [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ],
    "vscode": [
        str(Path.home() / r"AppData\Local\Programs\Microsoft VS Code\Code.exe"),
        r"C:\Program Files\Microsoft VS Code\Code.exe",
    ],
}

BLOCKED_HOTKEYS = {
    ("win", "r"),
    ("winleft", "r"),
    ("winright", "r"),
    ("ctrl", "alt", "delete"),
    ("ctrl", "alt", "del"),
}


def _safe_screenshot_name(raw_name: str, default_name: str = "desktop.png") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", Path(raw_name or default_name).name)
    if not cleaned.lower().endswith(".png"):
        cleaned += ".png"
    return cleaned or default_name


def collect_system_telemetry_sync() -> Dict[str, Any]:
    """Collect real-time CPU, RAM, battery, active window, and top process telemetry."""
    import psutil

    cpu_percent = psutil.cpu_percent(interval=0.1)
    vm = psutil.virtual_memory()
    battery = psutil.sensors_battery()

    processes: List[Dict[str, Any]] = []
    for proc in psutil.process_iter(["pid", "name", "memory_percent"]):
        try:
            info = proc.info
            processes.append(
                {
                    "pid": info["pid"],
                    "name": info["name"],
                    "memory_percent": round(float(info.get("memory_percent") or 0.0), 2),
                }
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    processes.sort(key=lambda p: p["memory_percent"], reverse=True)

    active_window = None
    screen_size = None
    try:
        import pygetwindow as gw

        win = gw.getActiveWindow()
        active_window = win.title if win else None
    except Exception:
        active_window = None

    try:
        import pyautogui

        w, h = pyautogui.size()
        screen_size = {"width": int(w), "height": int(h)}
    except Exception:
        screen_size = None

    return {
        "cpu_percent": cpu_percent,
        "cpu_cores": psutil.cpu_count(logical=True),
        "ram_used_gb": round(vm.used / (1024**3), 2),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_percent": vm.percent,
        "battery_percent": round(battery.percent, 1) if battery else None,
        "power_plugged": battery.power_plugged if battery else None,
        "active_window": active_window,
        "screen_size": screen_size,
        "top_processes": processes[:8],
    }


def validate_gui_action(args: "DesktopGuiActionInput", screen_w: int, screen_h: int) -> None:
    """Validate bounds and block dangerous OS-escape hotkeys."""
    if args.action in {"click", "double_click", "move"}:
        if args.x is None or args.y is None:
            raise ToolExecutionError(f"Action '{args.action}' requires x and y coordinates.")
        if not (0 <= args.x <= screen_w and 0 <= args.y <= screen_h):
            raise SecurityViolationError(
                f"Coordinates ({args.x}, {args.y}) outside screen bounds {screen_w}x{screen_h}."
            )
    elif args.action == "typewrite":
        if not args.text:
            raise ToolExecutionError("Action 'typewrite' requires 'text'.")
    elif args.action == "press":
        if not args.keys or len(args.keys) != 1:
            raise ToolExecutionError("Action 'press' requires exactly one key in 'keys'.")
    elif args.action == "hotkey":
        if not args.keys or len(args.keys) < 2:
            raise ToolExecutionError("Action 'hotkey' requires at least two keys in 'keys'.")
        normalized = tuple(k.strip().lower() for k in args.keys)
        if normalized in BLOCKED_HOTKEYS:
            raise SecurityViolationError(
                f"Blocked dangerous hotkey combination: {'+'.join(normalized)}"
            )
    elif args.action == "focus_window":
        if not args.window_title:
            raise ToolExecutionError("Action 'focus_window' requires 'window_title'.")


class EmptyDesktopInput(BaseModel):
    pass


class CaptureScreenInput(BaseModel):
    filename: str = Field(default="desktop_capture.png", max_length=120)


class LaunchAppInput(BaseModel):
    app_name: Literal["notepad", "calculator", "paint", "explorer", "edge", "chrome", "vscode"] = Field(
        ...,
        description="Allowlisted desktop application to launch.",
    )


class DesktopGuiActionInput(BaseModel):
    action: Literal[
        "click",
        "double_click",
        "move",
        "typewrite",
        "press",
        "hotkey",
        "scroll",
        "focus_window",
    ]
    x: Optional[int] = Field(default=None, ge=0, le=10000)
    y: Optional[int] = Field(default=None, ge=0, le=10000)
    text: Optional[str] = Field(default=None, max_length=1000)
    keys: Optional[List[str]] = Field(default=None, max_length=4)
    scroll_amount: int = Field(default=0, ge=-2000, le=2000)
    window_title: Optional[str] = Field(default=None, max_length=200)


def register_desktop_tools(
    registry: ToolRegistry,
    settings: Settings,
) -> None:
    """Register Milestone 2 desktop telemetry & PyAutoGUI control tools."""
    if not settings.enable_desktop_control:
        return

    timeout = settings.tool_execution_timeout_seconds

    async def handle_telemetry(_: EmptyDesktopInput) -> str:
        data = await asyncio.to_thread(collect_system_telemetry_sync)
        return json.dumps(data, indent=2)

    async def handle_list_windows(_: EmptyDesktopInput) -> str:
        def _list() -> List[str]:
            import pygetwindow as gw

            titles = [t.strip() for t in gw.getAllTitles() if t and t.strip()]
            return sorted(set(titles))[:40]

        titles = await asyncio.to_thread(_list)
        return json.dumps({"open_windows": titles, "count": len(titles)}, indent=2)

    async def handle_capture_screen(args: CaptureScreenInput) -> str:
        approved = settings.resolved_approved_directories()
        safe_name = _safe_screenshot_name(args.filename, "desktop_capture.png")
        out_path = validate_approved_path(f"_screenshots/{safe_name}", approved)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        def _snap() -> Dict[str, Any]:
            import pyautogui

            img = pyautogui.screenshot()
            img.save(str(out_path))
            return {"width": img.width, "height": img.height}

        dims = await asyncio.to_thread(_snap)
        return json.dumps(
            {
                "screenshot_file": safe_name,
                "saved_path": str(out_path),
                **dims,
            },
            indent=2,
        )

    async def handle_launch_app(args: LaunchAppInput) -> str:
        candidates = ALLOWED_APPS.get(args.app_name)
        if not candidates:
            raise SecurityViolationError(f"Application '{args.app_name}' is not allowlisted.")

        exe_to_run: Optional[str] = None
        for cand in candidates:
            if not ("\\" in cand or "/" in cand) or os.path.exists(cand):
                exe_to_run = cand
                break

        if not exe_to_run:
            raise ToolExecutionError(
                f"Allowlisted application '{args.app_name}' was not found on this machine."
            )

        proc = await asyncio.to_thread(
            lambda: subprocess.Popen([exe_to_run], shell=False)
        )
        return json.dumps(
            {
                "launched": args.app_name,
                "executable": exe_to_run,
                "pid": proc.pid,
            },
            indent=2,
        )

    async def handle_gui_action(args: DesktopGuiActionInput) -> str:
        def _act() -> Dict[str, Any]:
            import pyautogui

            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = 0.08
            screen_w, screen_h = pyautogui.size()
            validate_gui_action(args, int(screen_w), int(screen_h))

            if args.action == "click":
                pyautogui.click(args.x, args.y)
            elif args.action == "double_click":
                pyautogui.doubleClick(args.x, args.y)
            elif args.action == "move":
                pyautogui.moveTo(args.x, args.y, duration=0.2)
            elif args.action == "typewrite":
                pyautogui.write(args.text or "", interval=0.02)
            elif args.action == "press":
                pyautogui.press((args.keys or [""])[0])
            elif args.action == "hotkey":
                pyautogui.hotkey(*(k.strip().lower() for k in (args.keys or [])))
            elif args.action == "scroll":
                pyautogui.scroll(args.scroll_amount)
            elif args.action == "focus_window":
                import pygetwindow as gw

                matches = gw.getWindowsWithTitle(args.window_title or "")
                if not matches:
                    raise ToolExecutionError(
                        f"No open window matching '{args.window_title}'."
                    )
                win = matches[0]
                if win.isMinimized:
                    win.restore()
                win.activate()
                return {"action": "focus_window", "focused_title": win.title}

            return {"action": args.action, "status": "executed"}

        res = await asyncio.to_thread(_act)
        return json.dumps(res, indent=2)

    registry.register(
        RegisteredTool(
            name="get_system_telemetry",
            description="Get live CPU, RAM, battery, active window, screen resolution, and top processes.",
            input_model=EmptyDesktopInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout,
            handler=handle_telemetry,
        )
    )
    registry.register(
        RegisteredTool(
            name="list_open_windows",
            description="List currently open desktop window titles.",
            input_model=EmptyDesktopInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout,
            handler=handle_list_windows,
        )
    )
    registry.register(
        RegisteredTool(
            name="capture_screen",
            description="Capture a desktop screenshot saved inside approved _screenshots.",
            input_model=CaptureScreenInput,
            permission_level=PermissionLevel.AUTOMATIC,
            timeout_seconds=timeout,
            handler=handle_capture_screen,
        )
    )
    registry.register(
        RegisteredTool(
            name="desktop_launch_app",
            description="Launch an allowlisted Windows app (notepad, calculator, paint, explorer, edge, chrome, vscode). Requires human approval.",
            input_model=LaunchAppInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout,
            handler=handle_launch_app,
        )
    )
    registry.register(
        RegisteredTool(
            name="desktop_gui_action",
            description=(
                "Perform a PyAutoGUI desktop action (click, double_click, move, typewrite, press, "
                "hotkey, scroll, focus_window) with FAILSAFE enabled. Requires human approval."
            ),
            input_model=DesktopGuiActionInput,
            permission_level=PermissionLevel.APPROVAL_REQUIRED,
            timeout_seconds=timeout,
            handler=handle_gui_action,
        )
    )
