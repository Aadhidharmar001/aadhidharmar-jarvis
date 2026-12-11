# JARVIS AI — Personal Autonomous Operating Assistant

JARVIS is a modular, security-first, local-first personal AI operating assistant built with **FastAPI**, **LangGraph**, **SQLite**, and a responsive **Progressive Web App (PWA)** dashboard.

## Current Status: Autonomous Software Development Engine Complete

### Implemented Features
- **FastAPI Backend**: Async REST API for chat, projects & autonomous dev runs (`/api/projects`, `/api/dev-runs/{run_id}`, `/api/router/status`), tasks, approvals, semantic memory, knowledge RAG (`/api/knowledge`), reminders, daily briefings, scheduled automations, notifications, tools, live telemetry, screenshots, settings, voice capabilities, and health.
- **Reliable Native Tool Calling & LangGraph Orchestration**: Prefers native structured `tool_calls` (Ollama, Gemini, OpenAI) with Pydantic argument validation, safe JSON repair (zero `eval()`), and bounded self-correction retries across specialist modes (`research`, `coding`, `computer`, `assistant`, `general`).
- **Autonomous Software Development Engine (`DevAgent`)**: Stateful LangGraph engineering loop that plans architecture, creates/modifies files inside isolated project workspaces, executes `pytest` and `ruff`, interprets test tracebacks to iteratively patch failures under bounded step/debug budgets, and verifies ASGI/FastAPI app startup against `/health`.
- **Sandboxed Project Workspace Manager**: Manages projects under `WORKSPACE_ROOT` (`./data/workspaces` by default) with canonical path containment, Windows NTFS junction/reparse-point and symlink checks, incremental search-replace & unified-diff patching (`workspace_patch_file`), and automatic pre-edit checkpoints + rollback (`workspace_restore_checkpoint`).
- **Controlled Execution Engine**: Runs allowlisted argument lists (`python`, `pytest`, `ruff`, `git`, optional `node`/`npm`, and ASGI startup verification) with `shell=False`, strict timeout + process-tree termination, output caps, and secret-stripped environment variables. No unrestricted PowerShell/CMD execution.
- **Authorized Workspace Autonomy Mode**: Projects configured with `autonomy_mode="authorized_workspace"` allow routine in-workspace edits and local test runs autonomously (still fully audited), while deletions (`workspace_delete_file`), package installation (`workspace_install_packages`, `workspace_npm_install`), remote git (`workspace_git_remote`), outside access, and Level 3 operations remain approval-gated or permanently blocked.
- **Hybrid Model Router**: Local **Ollama** (`llama3.2`) is the default provider. Optional user-controlled cloud routing (`local_only`, `hybrid_auto`, `cloud_preferred`) enforces daily token budgets (`CLOUD_DAILY_TOKEN_BUDGET`), `private_local_only` project locks, and automatic secret detection before sending prompts off-host.
- **Vector RAG, Memory & Proactive Assistant**: SQLite-backed document indexing, semantic memory, reminders, tactical briefings, scheduler, Google Workspace OAuth2 tools, and futuristic PWA HUD dashboard with a live **Dev** project workspace & execution tracker.

## Prerequisites (Windows 10/11)

- **Python 3.11+** (tested on Python 3.13 and 3.15 inside `backend\.venv`)
- **Ollama** (recommended for free local AI): Install via `winget install Ollama.Ollama`, then run `ollama pull llama3.2`
- **Git** for workspace versioning (`workspace_git_read`, `workspace_git_local`)
- **Ruff** (`ruff>=0.8.0`, included in `backend/requirements.txt`) for automated lint/format checks
- *(Optional)* **Node.js / npm** for JavaScript/Node workspace commands
- *(Optional)* **Google Gemini API Key** or **OpenAI API Key** for opt-in hybrid cloud routing

## Configuration (`.env`)

Copy `.env.example` to `.env` before first launch. Key settings for the Autonomous Software Development Engine:
- `WORKSPACE_ROOT=./data/workspaces` — Sandboxed root folder for JARVIS-managed software projects (direct edits inside `.git/`, `.jarvis/`, and `.venv/` are blocked)
- `COMMAND_EXECUTION_TIMEOUT_SECONDS=45`, `MAX_DEV_STEPS_PER_RUN=24`, `MAX_DEBUG_ITERATIONS=4` — Bounded execution budgets
- `EXECUTION_ISOLATION_BACKEND=none` (`none` | `docker`) — Autonomous execution of untrusted code is **disabled by default** on Windows bare host (`none`) and requires human approval per execution; Win32 Job Objects still enforce RAM/process/CPU limits and process-tree termination
- `MODEL_ROUTING_MODE=local_only` (`local_only` | `hybrid_auto` | `cloud_preferred`)
- `CLOUD_ROUTING_ENABLED=false` & `CLOUD_DAILY_TOKEN_BUDGET=200000` — Explicit user opt-in and daily cap before routing off-host

## Setup & Launch (Windows PowerShell)

```powershell
cd e:\javis\jarvis-ai

# 1. Copy environment template
Copy-Item .env.example .env

# 2. Create virtual environment (or use `uv venv`) and install dependencies
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# If using uv-managed .venv:
# uv pip install -r requirements.txt

# 3. Start the JARVIS server (serves both API & PWA dashboard)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Or run the startup helper (if PowerShell restricts `.ps1` script execution, bypass policy explicitly):
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

Then open **http://127.0.0.1:8000** in Chrome or Edge.

## Running Automated Tests & Lint

```powershell
cd e:\javis\jarvis-ai\backend
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m ruff check app
```

## Troubleshooting

- **LLM Offline**: Start Ollama (`ollama serve`) and ensure your model is pulled (`ollama pull llama3.2`), or open **Settings** in the dashboard to switch to `gemini` with `GEMINI_API_KEY` set in `.env`.
- **Voice Input Unavailable**: Browser Speech Recognition requires Chrome or Edge over `localhost` or `https://`. Text input always works as a fallback.
- **401 Unauthorized**: If you set `JARVIS_API_TOKEN` in `.env`, enter the same token in Dashboard -> Settings -> API Bearer Token.
