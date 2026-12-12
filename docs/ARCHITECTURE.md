# JARVIS AI — System Architecture & Design Specification

## 1. Overview
JARVIS is a modular, extensible, security-first Personal Autonomous AI Operating Assistant designed for Windows 10/11 (host) and Android (responsive PWA client). It prioritizes local-first execution, zero/minimal API cost, strict human-in-the-loop governance, and clean separation of concerns.

## 2. High-Level Architecture

```
+-------------------------------------------------------------------+
|                   USER INTERFACE LAYER (PWA)                      |
|  Windows Desktop Browser  |  Android Mobile Browser (Tailscale)   |
|  - Futuristic Dark/Cyan UI    - Web Speech API STT / TTS          |
|  - Animated Voice Waveform    - Live Task & Approval Panels       |
+---------------------------------+---------------------------------+
                                  | HTTP / REST + Bearer/API Token
                                  v
+-------------------------------------------------------------------+
|                     FASTAPI BACKEND LAYER                         |
|  routes_chat | routes_projects | routes_tasks | routes_approvals  |
|  routes_memory | routes_tools | routes_settings | routes_health   |
+---------------------------------+---------------------------------+
                                  |
          +-----------------------+-----------------------+
          v                       v                       v
+-------------------+   +-------------------+   +-------------------+
|  SECURITY LAYER   |   |  LANGGRAPH BRAIN  |   | WORKSPACE & EXEC  |
| - 3-Level Policy  |   | - Supervisor +    |   | - WorkspaceManager|
| - Workspace Mode  |   |   Native Tools    |   | - Junction/Symlink|
| - Param Hash Lock |   | - DevAgent Loop   |   |   Sandbox & Diffs |
| - Secret Guard    |   | - HybridRouter    |   | - ControlledRunner|
| - Audit Logger    |   +---------+---------+   |   (shell=False)   |
+-------------------+             |             +-------------------+
                                  v
+-------------------------------------------------------------------+
|                   CENTRALIZED TOOL REGISTRY                       |
|  Level 1 (Auto): workspace_read_file, workspace_inspect_tree,     |
|                  workspace_git_read, recall_memory, web_search    |
|  Level 2 / Authorized Workspace: workspace_write_file,            |
|                  workspace_patch_file, workspace_run_pytest,      |
|                  workspace_run_ruff, workspace_verify_app         |
|  Level 2 (Always Approval): workspace_delete_file,                |
|                  workspace_install_packages, workspace_git_remote |
|  Level 3 (Restricted): never exposed / always denied              |
+-------------------------------------------------------------------+
```

## 3. Technology Stack & Trade-offs

| Component | Selection | Rationale |
|---|---|---|
| **Backend** | Python 3.13 + FastAPI + Uvicorn | Async-native, Pydantic validation, clean OpenAPI docs. |
| **Orchestration** | LangGraph | Stateful cyclic graphs for planning, tool execution, human-in-the-loop pause/resume, and verification. |
| **LLM Abstraction** | Custom async provider (`ollama`, `gemini`, `openai`) | No vendor lock-in; local Ollama works offline at \$0 cost; Gemini free tier supported. |
| **Database** | SQLite (`aiosqlite`) | Zero-setup local persistence; repository pattern allows clean migration to PostgreSQL + `pgvector`. |
| **Frontend** | Vanilla ES6+ PWA (HTML5/CSS3/JS) | Zero Node.js build dependency; runs natively from FastAPI; responsive on desktop & Android. |
| **Voice** | Browser Web Speech API (STT/TTS) + optional backend TTS/STT hooks | Immediate local/browser support without heavy GPU downloads; extensible to Faster-Whisper & Piper. |
| **Testing** | `pytest` + `pytest-asyncio` + `httpx` | Fast, deterministic unit & integration testing of security, tools, workflows, and APIs. |

## 4. Database Schema (SQLite)

- `conversations`: `id (TEXT PK)`, `title`, `created_at`, `updated_at`
- `messages`: `id (TEXT PK)`, `conversation_id (FK)`, `role (user|assistant|system|tool)`, `content`, `metadata_json`, `created_at`
- `tasks`: `id (TEXT PK)`, `conversation_id`, `description`, `interpreted_objective`, `specialist`, `task_kind`, `plan_json`, `status (listening|thinking|planning|executing|waiting_for_approval|completed|failed|paused|cancelled|queued|interrupted)`, `progress (INT)`, `tool_calls_json`, `result_json`, `error`, `approval_id`, `worker_instance_id`, `last_heartbeat_at`, `state_json`, `idempotency_key`, `parent_task_id`, `created_at`, `updated_at`, `completed_at`
- `approvals`: `id (TEXT PK)`, `task_id`, `conversation_id`, `tool_name`, `arguments_json`, `action_hash (TEXT)`, `context_json`, `execution_idempotency_key`, `status (pending|approved|rejected|expired)`, `reason`, `decided_by`, `created_at`, `decided_at`
- `tool_executions`: `idempotency_key (TEXT PK)`, `task_id`, `approval_id`, `tool_name`, `action_hash`, `status`, `result_json`, `error`, `created_at`, `completed_at`
- `memories`: `id (TEXT PK)`, `category (preference|project|instruction|summary|fact|active_task)`, `content`, `importance (INT)`, `expires_at`, `embedding_json`, `source`, `status (active|superseded|expired)`, `superseded_by`, `conflict_note`, `created_at`, `updated_at`
- `audit_logs`: `id (TEXT PK)`, `timestamp`, `actor`, `action`, `tool_name`, `permission_level`, `parameters_json`, `action_hash`, `decision (allowed|denied|approval_required|approved|rejected)`, `outcome`, `details`
- `settings`: `key (TEXT PK)`, `value_json`, `updated_at`
- `workspace_projects`: `id (TEXT PK)`, `name (UNIQUE)`, `root_path`, `description`, `autonomy_mode (manual|authorized_workspace)`, `private_local_only (INT)`, `last_test_status`, `last_test_summary`, `created_at`, `updated_at`
- `dev_runs`: `id (TEXT PK)`, `project_id (FK)`, `task_id (FK)`, `goal`, `status`, `phase`, `plan_json`, `files_modified_json`, `commands_executed_json`, `test_results_json`, `errors_json`, `debug_attempts`, `summary`, `created_at`, `updated_at`, `completed_at`
- `model_usage`: `date_utc`, `provider`, `tokens_used`, `requests_count` (`PRIMARY KEY (date_utc, provider)`)

## 5. Security Model

### 5.1 Three-Level Permission Model & Execution Isolation Policy
1. **LEVEL 1 — AUTOMATIC**: Safe read-only or non-destructive actions (`get_system_health`, `list_approved_files`, `read_approved_file`, `web_search`, `recall_memory`, `workspace_list_projects`, `workspace_create_project`, `workspace_inspect_tree`, `workspace_read_file`, `workspace_git_read`).
2. **LEVEL 2 — APPROVAL REQUIRED**: State-changing or external actions. Execution pauses, a pending approval record is created with a SHA-256 `action_hash` of `(tool_name, canonical_arguments_json)`, and the user must explicitly approve via the dashboard/API.
   - **Authorized Workspace Edits (`autonomy_mode="authorized_workspace"`)**: Inside an authorized workspace, file creation, patching, and local git commits (`autonomy_category="workspace_edit"`: `workspace_create_directory`, `workspace_write_file`, `workspace_patch_file`, `workspace_rename_file`, `workspace_restore_checkpoint`, `workspace_git_local`) execute autonomously and are recorded as `allowed_autonomous` in `audit_logs`. Direct file access under `.git/`, `.jarvis/`, and `.venv/` is strictly blocked.
   - **Untrusted Code Execution Boundary (`autonomy_category="workspace_test"`)**: Running project code (`workspace_run_python`, `workspace_run_pytest`, `workspace_run_ruff`, `workspace_verify_app`) is **disabled for autonomous execution** when `EXECUTION_ISOLATION_BACKEND=none` (the honest Windows bare-host default without Docker/VM container isolation) and requires explicit human approval per execution. When a hardened Docker isolation backend is configured and reachable (`EXECUTION_ISOLATION_BACKEND=docker`), container isolation (`--network=none --cap-drop=ALL --security-opt=no-new-privileges:true --user=65534:65534 --read-only`) permits autonomous in-workspace test runs.
   - **Always Approval-Gated Sensitive Operations (`autonomy_category="sensitive"`)**: `workspace_delete_file`, `workspace_install_packages` (targeting dedicated `project_root/.venv` only), `workspace_npm_install` (with `--ignore-scripts`), `workspace_run_node` (blocked from `install`/`ci`, inspects `package.json` scripts and enforces `--ignore-scripts`), `workspace_git_remote` (`push`, `pull`, `fetch`), and external assistant actions ALWAYS require human approval.
3. **LEVEL 3 — RESTRICTED**: Financial transactions, credential access, unrestricted shell (`shell=True`, PowerShell/CMD), deleting critical system data (`delete_system_data`), `pip` via general Python execution. Permanently blocked at the policy layer.

### 5.2 Core Security Controls
- **Parameter-Bound Approvals**: Approving an action verifies `action_hash == sha256(tool_name + canonical_json(args))`. Any parameter tampering invalidates the approval.
- **No AI Self-Approval**: Approval endpoints validate user identity/token and cannot be called by agent tools.
- **Filesystem & Workspace Sandbox**: File and workspace tools resolve canonical paths, reject path traversal, symlink escapes, Windows NTFS junctions/reparse points, and block writes inside `.git/`, `.jarvis/`, and `.venv/`.
- **Hardened Command Runner (`ControlledCommandRunner`)**: Executes allowlisted argv commands (`shell=False`), excludes workspace directories from executable `PATH` lookups (`NoDefaultCurrentDirectoryInExePath=1`), enforces OS Win32 Job Object limits (`memory_limit_mb`, `max_processes`, `cpu_percent`, `KILL_ON_JOB_CLOSE`), isolates `TEMP`/`TMP`/`HOME`/`APPDATA`/`GIT_CONFIG_GLOBAL` inside `.jarvis/runtime`, forces `-c core.hooksPath=<empty>` / `core.fsmonitor=false` on Git, excludes `pip` from general Python execution (`PIP_REQUIRE_VIRTUALENV=1`), and forces package installs strictly into project-local `.venv`.
- **Durable Background Runs (`DevRunManager`)**: `POST /api/projects/{id}/develop` schedules background runs decoupled from HTTP requests, blocks duplicate concurrent runs per project (`HTTP 409`), persists snapshots across approval pauses, supports `/api/dev-runs/{id}/cancel`, and marks unfinished runs `interrupted` (never `completed`) on restart.
- **Prompt Injection Defense & Secret Protection**: Tool outputs are wrapped with provenance boundaries and sanitized before re-entering LLM context; `HybridModelRouter` enforces `private_local_only` locks and blocks silent cloud exfiltration if secrets are detected in prompts.
- **Rate Limiting & Timeouts**: Sliding-window rate limiter on API/tool calls and execution timeouts on every tool and command.
- **Local-First Network**: Binds to `127.0.0.1` by default; optional `JARVIS_API_TOKEN` authentication required for remote/Tailscale access.

## 6. API Specification

- `GET /api/health` — System health, DB status, active LLM provider & connectivity.
- `GET /api/execution/status` — Host execution isolation capability, active Win32/cgroup limits, and honest limitations.
- `POST /api/chat` — Send message, run LangGraph workflow (sync or `background: true` with optional `idempotency_key`), return response/queued task, interpreted objective, plan, tool activity, and any pending approval.
- `GET /api/conversations` / `GET /api/conversations/{id}/messages` — Persistent conversation history.
- `GET /api/tasks` / `GET /api/tasks/{id}` / `POST /api/tasks/execute` / `POST /api/tasks/{id}/cancel` — Durable universal task scheduling, tracking, and genuine coroutine/subprocess cancellation.
- `GET /api/approvals` / `POST /api/approvals/{id}/decide` — List pending approvals and approve/reject with exact parameter hash verification, idempotency ledger protection, and full multi-step checkpoint resumption.
- `GET /api/events` — Server-Sent Events stream delivering real-time active task progress, unread notifications, and pending approvals to the PWA.
- `GET /api/tools` — List registered tools, schemas, and permission levels (`develop_project`, workspace tools, and assistant/system tools).
- `GET /api/projects` / `POST /api/projects` / `GET /api/projects/{id}` / `PATCH /api/projects/{id}` — Workspace project creation, file tree inspection, and autonomy/privacy configuration.
- `POST /api/projects/{id}/develop` / `GET /api/projects/{id}/runs` / `GET /api/dev-runs/{run_id}` / `POST /api/dev-runs/{run_id}/cancel` — Start durable background `DevAgent` builds, poll real persisted state, and cancel active builds cleanly.
- `GET /api/router/status` — Inspect hybrid model router mode, daily cloud token budget, and per-provider token consumption.
- `GET /api/memory` / `POST /api/memory` / `POST /api/memory/{id}/restore` / `DELETE /api/memory/{id}` — Personal memory management with provenance tracking, conflict history, and expiration pruning.
- `GET /api/settings` / `PUT /api/settings` — Provider, model, voice, and hybrid routing configuration.
- `GET /api/audit` — Recent security audit log entries.
- `POST /api/voice/synthesize` & `POST /api/voice/transcribe` — Backend voice capability status & hooks.

## 7. Implemented Capabilities & Open-Source Architectural Influences
- **Universal Task Engine & Intelligence Core**: `UniversalTaskEngine` provides shared async execution across all specialist domains (`research`, `coding`, `computer`, `assistant`, `general`) with worker ownership (`worker_instance_id`), heartbeats, genuine cancellation, startup `interrupted` recovery, idempotent external side-effect ledger (`tool_executions`), structured request classification (`classify_request`), bounded specialist handoffs, and privacy-aware local-to-cloud fallback (`HybridModelRouter`).
- **Autonomous Software Development Engine**: Combines `WorkspaceManager`, `ControlledCommandRunner`, `HybridModelRouter`, `DevAgent`, and the Dashboard **Dev** tab to plan, scaffold, patch, lint, test, debug, and verify live FastAPI/Python applications.
- **Open-Source Patterns Adopted**:
  - **Native Tool Calling & Strict Schema Repair** (inspired by `ollama-agent` and LangGraph tool-calling agents): prefers native `tool_calls` from Ollama/Gemini/OpenAI with Pydantic validation and bounded correction turns instead of fragile regex-only output scraping or `eval()`.
  - **Search-Replace & Unified Diff Patching + Automatic Checkpoints** (inspired by Aider and OpenHands): `workspace_patch_file` supports deterministic search-replace blocks and unified diffs with pre-modification `.jarvis/checkpoints` snapshots rather than overwriting whole files blindly.
  - **Bounded Autonomous Test/Debug Verification Loops** (inspired by SWE-agent): `DevAgent` enforces hard `MAX_DEV_STEPS_PER_RUN` and `MAX_DEBUG_ITERATIONS` budgets and separates intermediate tool logs from final verified summaries.
