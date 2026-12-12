from __future__ import annotations

from enum import Enum, IntEnum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class PermissionLevel(IntEnum):
    AUTOMATIC = 1
    APPROVAL_REQUIRED = 2
    RESTRICTED = 3


class TaskStatus(str, Enum):
    QUEUED = "queued"
    LISTENING = "listening"
    THINKING = "thinking"
    PLANNING = "planning"
    EXECUTING = "executing"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    PAUSED = "paused"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


class MemoryCategory(str, Enum):
    PREFERENCE = "preference"
    PROJECT = "project"
    INSTRUCTION = "instruction"
    SUMMARY = "summary"
    FACT = "fact"
    ACTIVE_TASK = "active_task"


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=16000)
    conversation_id: Optional[str] = None
    voice_mode: bool = False
    background: bool = False
    idempotency_key: Optional[str] = Field(default=None, max_length=120)


class TaskExecuteRequest(BaseModel):
    goal: str = Field(..., min_length=1, max_length=16000)
    conversation_id: Optional[str] = None
    voice_mode: bool = False
    specialist_hint: Optional[str] = Field(default=None, max_length=40)
    idempotency_key: Optional[str] = Field(default=None, max_length=120)


class ToolCallSummary(BaseModel):
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    permission_level: PermissionLevel
    status: str
    output: Optional[Any] = None
    error: Optional[str] = None


class ApprovalRecord(BaseModel):
    id: str
    task_id: str
    conversation_id: str
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    action_hash: str
    context: Dict[str, Any] = Field(default_factory=dict)
    execution_idempotency_key: Optional[str] = None
    status: ApprovalStatus
    reason: str
    decided_by: Optional[str] = None
    created_at: str
    decided_at: Optional[str] = None


class ToolExecutionRecord(BaseModel):
    idempotency_key: str
    task_id: str
    approval_id: Optional[str] = None
    tool_name: str
    action_hash: str
    status: str
    result: Optional[Any] = None
    error: Optional[str] = None
    created_at: str
    completed_at: Optional[str] = None


class ApprovalDecisionRequest(BaseModel):
    decision: str = Field(..., pattern="^(approve|reject)$")
    reason: Optional[str] = Field(default=None, max_length=500)


class TaskRecord(BaseModel):
    id: str
    conversation_id: str
    description: str
    interpreted_objective: Optional[str] = None
    specialist: str = "general"
    task_kind: str = "general"
    plan: List[str] = Field(default_factory=list)
    status: TaskStatus
    progress: int = 0
    tool_calls: List[ToolCallSummary] = Field(default_factory=list)
    result: Optional[Any] = None
    error: Optional[str] = None
    approval_id: Optional[str] = None
    worker_instance_id: Optional[str] = None
    last_heartbeat_at: Optional[str] = None
    state_snapshot: Optional[Dict[str, Any]] = None
    idempotency_key: Optional[str] = None
    parent_task_id: Optional[str] = None
    created_at: str
    updated_at: str
    completed_at: Optional[str] = None


class ChatResponse(BaseModel):
    conversation_id: str
    task_id: str
    reply: str
    status: TaskStatus
    interpreted_objective: Optional[str] = None
    queued: bool = False
    plan: List[str] = Field(default_factory=list)
    tool_calls: List[ToolCallSummary] = Field(default_factory=list)
    pending_approval: Optional[ApprovalRecord] = None
    specialist: str = "general"
    provider_used: str
    model_used: str


class MessageRecord(BaseModel):
    id: str
    conversation_id: str
    role: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: str


class ConversationRecord(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str


class MemoryCreateRequest(BaseModel):
    category: MemoryCategory = MemoryCategory.FACT
    content: str = Field(..., min_length=1, max_length=4000)
    importance: int = Field(default=5, ge=1, le=10)
    expires_at: Optional[str] = None
    source: str = Field(default="manual", max_length=40)


class MemoryRecord(BaseModel):
    id: str
    category: MemoryCategory
    content: str
    importance: int
    expires_at: Optional[str] = None
    source: str = "user"
    status: str = "active"
    superseded_by: Optional[str] = None
    conflict_note: Optional[str] = None
    created_at: str
    updated_at: str


class ToolSpec(BaseModel):
    name: str
    description: str
    permission_level: PermissionLevel
    timeout_seconds: int
    parameters_schema: Dict[str, Any]


class SettingsPayload(BaseModel):
    llm_provider: str = Field(..., pattern="^(ollama|gemini|openai)$")
    llm_model: str = Field(..., min_length=1, max_length=120)
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    voice_stt_mode: str = Field(default="browser", pattern="^(browser|whisper)$")
    voice_tts_mode: str = Field(default="browser", pattern="^(browser|piper|off)$")
    wake_word_enabled: bool = False
    model_routing_mode: str = Field(
        default="local_only", pattern="^(local_only|hybrid_auto|cloud_preferred)$"
    )
    cloud_routing_enabled: bool = False
    cloud_daily_token_budget: int = Field(default=200000, ge=1000, le=10000000)


class HealthResponse(BaseModel):
    status: str
    version: str
    milestone: int
    database_ok: bool
    llm_provider: str
    llm_model: str
    llm_reachable: bool
    llm_detail: str
    approved_directories: List[str]
    auth_enabled: bool


class AuditLogRecord(BaseModel):
    id: str
    timestamp: str
    actor: str
    action: str
    tool_name: Optional[str] = None
    permission_level: Optional[int] = None
    parameters: Dict[str, Any] = Field(default_factory=dict)
    action_hash: Optional[str] = None
    decision: str
    outcome: str
    details: Optional[str] = None


class DocumentRecord(BaseModel):
    id: str
    file_path: str
    file_name: str
    file_hash: str
    file_size: int
    chunk_count: int
    embedding_model: str
    created_at: str
    updated_at: str


class KnowledgeMatch(BaseModel):
    chunk_id: str
    document_id: str
    file_name: str
    file_path: str
    chunk_index: int
    score: float
    content: str


class IngestRequest(BaseModel):
    path: str = Field(default="", max_length=500)


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)


class ReminderStatus(str, Enum):
    PENDING = "pending"
    TRIGGERED = "triggered"
    COMPLETED = "completed"
    DISMISSED = "dismissed"


class ReminderCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=240)
    notes: str = Field(default="", max_length=1000)
    due_at: str = Field(..., min_length=10, max_length=64)
    recurrence: str = Field(default="none", pattern="^(none|daily|weekly)$")


class ReminderRecord(BaseModel):
    id: str
    title: str
    notes: str = ""
    due_at: str
    recurrence: str = "none"
    status: ReminderStatus
    created_at: str
    triggered_at: Optional[str] = None


class NotificationRecord(BaseModel):
    id: str
    kind: str
    title: str
    message: str
    is_read: bool = False
    created_at: str


class ScheduledJobCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    job_type: str = Field(..., pattern="^(daily_briefing|knowledge_sync|reminder_sweep|custom_prompt)$")
    interval_minutes: int = Field(default=60, ge=1, le=10080)
    payload: Dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class ScheduledJobRecord(BaseModel):
    id: str
    name: str
    job_type: str
    interval_minutes: int
    payload: Dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    last_run_at: Optional[str] = None
    next_run_at: str
    created_at: str


class DailyBriefingResponse(BaseModel):
    generated_at: str
    summary: str
    telemetry: Dict[str, Any] = Field(default_factory=dict)
    pending_reminders: List[ReminderRecord] = Field(default_factory=list)
    pending_approvals_count: int = 0
    recent_tasks_count: int = 0
    google_workspace_connected: bool = False
    upcoming_events: List[Dict[str, Any]] = Field(default_factory=list)
    unread_emails: List[Dict[str, Any]] = Field(default_factory=list)


class WorkspaceProjectRecord(BaseModel):
    id: str
    name: str
    root_path: str
    description: str = ""
    autonomy_mode: str = "manual"
    private_local_only: bool = True
    status: str = "active"
    last_test_status: Optional[str] = None
    last_test_summary: Optional[str] = None
    created_at: str
    updated_at: str


class CreateProjectRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    description: str = Field(default="", max_length=500)
    autonomy_mode: str = Field(
        default="authorized_workspace", pattern="^(manual|authorized_workspace)$"
    )
    private_local_only: bool = True
    init_git: bool = True


class UpdateProjectRequest(BaseModel):
    autonomy_mode: Optional[str] = Field(
        default=None, pattern="^(manual|authorized_workspace)$"
    )
    private_local_only: Optional[bool] = None
    description: Optional[str] = Field(default=None, max_length=500)


class DevRunRecord(BaseModel):
    id: str
    project_id: str
    task_id: Optional[str] = None
    goal: str
    status: str
    phase: str
    progress: int = 0
    plan: List[str] = Field(default_factory=list)
    files_modified: List[str] = Field(default_factory=list)
    commands_executed: List[Dict[str, Any]] = Field(default_factory=list)
    test_results: Optional[Dict[str, Any]] = None
    app_verified: bool = False
    requires_app_verification: bool = False
    state_snapshot: Optional[Dict[str, Any]] = None
    errors: List[str] = Field(default_factory=list)
    debug_attempts: int = 0
    summary: Optional[str] = None
    created_at: str
    updated_at: str
    completed_at: Optional[str] = None


class DevelopProjectRequest(BaseModel):
    goal: str = Field(..., min_length=4, max_length=4000)
    conversation_id: Optional[str] = None
    max_steps: Optional[int] = Field(default=None, ge=1, le=40)
