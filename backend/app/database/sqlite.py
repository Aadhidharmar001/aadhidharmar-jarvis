from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiosqlite

from app.models.schemas import (
    ApprovalRecord,
    ApprovalStatus,
    AuditLogRecord,
    ConversationRecord,
    DevRunRecord,
    DocumentRecord,
    MemoryCategory,
    MemoryRecord,
    MessageRecord,
    NotificationRecord,
    ReminderRecord,
    ReminderStatus,
    ScheduledJobRecord,
    TaskRecord,
    TaskStatus,
    ToolCallSummary,
    ToolExecutionRecord,
    WorkspaceProjectRecord,
)

SCHEMA_FILE = Path(__file__).resolve().parent / "schema.sql"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteDatabase:
    """Async SQLite repository for JARVIS state, memory, tasks, approvals, and audits."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: Optional[aiosqlite.Connection] = None

    async def connect(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA foreign_keys=ON;")
        schema_sql = SCHEMA_FILE.read_text(encoding="utf-8")
        await self._conn.executescript(schema_sql)
        # Safe lightweight migrations across all tables for backward compatibility
        async with self._conn.execute("PRAGMA table_info(memories)") as cur:
            mem_cols = {row["name"] for row in await cur.fetchall()}
        for col_name, col_def in (
            ("embedding_json", "TEXT"),
            ("source", "TEXT NOT NULL DEFAULT 'user'"),
            ("status", "TEXT NOT NULL DEFAULT 'active'"),
            ("superseded_by", "TEXT"),
            ("conflict_note", "TEXT"),
        ):
            if col_name not in mem_cols:
                await self._conn.execute(f"ALTER TABLE memories ADD COLUMN {col_name} {col_def}")

        async with self._conn.execute("PRAGMA table_info(tasks)") as cur:
            task_cols = {row["name"] for row in await cur.fetchall()}
        for col_name, col_def in (
            ("interpreted_objective", "TEXT"),
            ("specialist", "TEXT NOT NULL DEFAULT 'general'"),
            ("task_kind", "TEXT NOT NULL DEFAULT 'general'"),
            ("worker_instance_id", "TEXT"),
            ("last_heartbeat_at", "TEXT"),
            ("state_json", "TEXT"),
            ("idempotency_key", "TEXT"),
            ("parent_task_id", "TEXT"),
        ):
            if col_name not in task_cols:
                await self._conn.execute(f"ALTER TABLE tasks ADD COLUMN {col_name} {col_def}")
        await self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status, updated_at DESC)"
        )
        await self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_tasks_idempotency ON tasks(idempotency_key) WHERE idempotency_key IS NOT NULL"
        )

        async with self._conn.execute("PRAGMA table_info(approvals)") as cur:
            ap_cols = {row["name"] for row in await cur.fetchall()}
        for col_name, col_def in (
            ("context_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("execution_idempotency_key", "TEXT"),
        ):
            if col_name not in ap_cols:
                await self._conn.execute(f"ALTER TABLE approvals ADD COLUMN {col_name} {col_def}")

        # Safe lightweight migrations for durable DevRun state tracking
        async with self._conn.execute("PRAGMA table_info(dev_runs)") as cur:
            dev_cols = {row["name"] for row in await cur.fetchall()}
        for col_name, col_def in (
            ("progress", "INTEGER NOT NULL DEFAULT 0"),
            ("app_verified", "INTEGER NOT NULL DEFAULT 0"),
            ("requires_app_verification", "INTEGER NOT NULL DEFAULT 0"),
            ("state_json", "TEXT"),
        ):
            if col_name not in dev_cols:
                await self._conn.execute(f"ALTER TABLE dev_runs ADD COLUMN {col_name} {col_def}")
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database connection is not initialized.")
        return self._conn

    async def ping(self) -> bool:
        try:
            async with self.conn.execute("SELECT 1") as cur:
                row = await cur.fetchone()
                return row is not None
        except Exception:
            return False

    # --- Conversations & Messages ---

    async def create_conversation(
        self, title: str = "New Session", conversation_id: Optional[str] = None
    ) -> ConversationRecord:
        cid = conversation_id or str(uuid.uuid4())
        now = utc_now_iso()
        await self.conn.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (cid, title[:120], now, now),
        )
        await self.conn.commit()
        return ConversationRecord(id=cid, title=title[:120], created_at=now, updated_at=now)

    async def get_conversation(self, conversation_id: str) -> Optional[ConversationRecord]:
        async with self.conn.execute(
            "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
        ) as cur:
            row = await cur.fetchone()
            if not row:
                return None
            return ConversationRecord(**dict(row))

    async def list_conversations(self, limit: int = 30) -> List[ConversationRecord]:
        async with self.conn.execute(
            "SELECT * FROM conversations ORDER BY updated_at DESC LIMIT ?", (limit,)
        ) as cur:
            rows = await cur.fetchall()
            return [ConversationRecord(**dict(r)) for r in rows]

    async def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MessageRecord:
        mid = str(uuid.uuid4())
        now = utc_now_iso()
        meta_json = json.dumps(metadata or {})
        await self.conn.execute(
            """
            INSERT INTO messages (id, conversation_id, role, content, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (mid, conversation_id, role, content, meta_json, now),
        )
        await self.conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )
        await self.conn.commit()
        return MessageRecord(
            id=mid,
            conversation_id=conversation_id,
            role=role,
            content=content,
            metadata=metadata or {},
            created_at=now,
        )

    async def list_messages(
        self, conversation_id: str, limit: int = 100
    ) -> List[MessageRecord]:
        async with self.conn.execute(
            """
            SELECT * FROM (
                SELECT * FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at DESC
                LIMIT ?
            ) sub
            ORDER BY created_at ASC
            """,
            (conversation_id, limit),
        ) as cur:
            rows = await cur.fetchall()
            return [
                MessageRecord(
                    id=r["id"],
                    conversation_id=r["conversation_id"],
                    role=r["role"],
                    content=r["content"],
                    metadata=json.loads(r["metadata_json"] or "{}"),
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    # --- Tasks ---

    async def create_task(
        self,
        conversation_id: str,
        description: str,
        status: TaskStatus = TaskStatus.THINKING,
        plan: Optional[List[str]] = None,
        *,
        interpreted_objective: Optional[str] = None,
        specialist: str = "general",
        task_kind: str = "general",
        worker_instance_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        parent_task_id: Optional[str] = None,
    ) -> TaskRecord:
        tid = str(uuid.uuid4())
        now = utc_now_iso()
        hb = now if worker_instance_id else None
        await self.conn.execute(
            """
            INSERT INTO tasks (
                id, conversation_id, description, interpreted_objective, specialist,
                task_kind, plan_json, status, progress, tool_calls_json,
                worker_instance_id, last_heartbeat_at, idempotency_key, parent_task_id,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tid,
                conversation_id,
                description,
                interpreted_objective,
                specialist,
                task_kind,
                json.dumps(plan or []),
                status.value,
                0,
                "[]",
                worker_instance_id,
                hb,
                idempotency_key,
                parent_task_id,
                now,
                now,
            ),
        )
        await self.conn.commit()
        return TaskRecord(
            id=tid,
            conversation_id=conversation_id,
            description=description,
            interpreted_objective=interpreted_objective,
            specialist=specialist,
            task_kind=task_kind,
            plan=plan or [],
            status=status,
            progress=0,
            tool_calls=[],
            worker_instance_id=worker_instance_id,
            last_heartbeat_at=hb,
            idempotency_key=idempotency_key,
            parent_task_id=parent_task_id,
            created_at=now,
            updated_at=now,
        )

    async def update_task(
        self,
        task_id: str,
        *,
        status: Optional[TaskStatus] = None,
        interpreted_objective: Optional[str] = None,
        specialist: Optional[str] = None,
        task_kind: Optional[str] = None,
        plan: Optional[List[str]] = None,
        progress: Optional[int] = None,
        tool_calls: Optional[List[ToolCallSummary]] = None,
        result: Optional[Any] = None,
        error: Optional[str] = None,
        approval_id: Optional[str] = None,
        worker_instance_id: Optional[str] = None,
        last_heartbeat_at: Optional[str] = None,
        state_snapshot: Optional[Dict[str, Any]] = None,
        clear_state_snapshot: bool = False,
        completed_at: Optional[str] = None,
    ) -> Optional[TaskRecord]:
        existing = await self.get_task(task_id)
        if not existing:
            return None

        now = utc_now_iso()
        new_status = status.value if status else existing.status.value
        new_obj = (
            interpreted_objective
            if interpreted_objective is not None
            else existing.interpreted_objective
        )
        new_spec = specialist if specialist is not None else existing.specialist
        new_kind = task_kind if task_kind is not None else existing.task_kind
        new_plan = json.dumps(plan if plan is not None else existing.plan)
        new_progress = progress if progress is not None else existing.progress
        new_tools = json.dumps(
            [tc.model_dump() for tc in tool_calls]
            if tool_calls is not None
            else [tc.model_dump() for tc in existing.tool_calls]
        )
        new_result = json.dumps(result) if result is not None else (
            json.dumps(existing.result) if existing.result is not None else None
        )
        new_error = error if error is not None else existing.error
        new_approval_id = approval_id if approval_id is not None else existing.approval_id
        new_worker = (
            worker_instance_id
            if worker_instance_id is not None
            else existing.worker_instance_id
        )
        new_hb = (
            last_heartbeat_at
            if last_heartbeat_at is not None
            else (now if new_status in ("queued", "thinking", "planning", "executing") else existing.last_heartbeat_at)
        )
        if clear_state_snapshot:
            new_state_json = None
        elif state_snapshot is not None:
            new_state_json = json.dumps(state_snapshot)
        elif existing.state_snapshot is not None:
            new_state_json = json.dumps(existing.state_snapshot)
        else:
            new_state_json = None
        new_completed = completed_at if completed_at is not None else existing.completed_at

        await self.conn.execute(
            """
            UPDATE tasks SET
                status = ?, interpreted_objective = ?, specialist = ?, task_kind = ?,
                plan_json = ?, progress = ?, tool_calls_json = ?, result_json = ?,
                error = ?, approval_id = ?, worker_instance_id = ?, last_heartbeat_at = ?,
                state_json = ?, updated_at = ?, completed_at = ?
            WHERE id = ?
            """,
            (
                new_status,
                new_obj,
                new_spec,
                new_kind,
                new_plan,
                new_progress,
                new_tools,
                new_result,
                new_error,
                new_approval_id,
                new_worker,
                new_hb,
                new_state_json,
                now,
                new_completed,
                task_id,
            ),
        )
        await self.conn.commit()
        return await self.get_task(task_id)

    def _row_to_task(self, r: aiosqlite.Row) -> TaskRecord:
        keys = r.keys()
        return TaskRecord(
            id=r["id"],
            conversation_id=r["conversation_id"],
            description=r["description"],
            interpreted_objective=r["interpreted_objective"] if "interpreted_objective" in keys else None,
            specialist=r["specialist"] if "specialist" in keys and r["specialist"] else "general",
            task_kind=r["task_kind"] if "task_kind" in keys and r["task_kind"] else "general",
            plan=json.loads(r["plan_json"] or "[]"),
            status=TaskStatus(r["status"]),
            progress=r["progress"],
            tool_calls=[ToolCallSummary(**t) for t in json.loads(r["tool_calls_json"] or "[]")],
            result=json.loads(r["result_json"]) if r["result_json"] else None,
            error=r["error"],
            approval_id=r["approval_id"],
            worker_instance_id=r["worker_instance_id"] if "worker_instance_id" in keys else None,
            last_heartbeat_at=r["last_heartbeat_at"] if "last_heartbeat_at" in keys else None,
            state_snapshot=json.loads(r["state_json"])
            if ("state_json" in keys and r["state_json"])
            else None,
            idempotency_key=r["idempotency_key"] if "idempotency_key" in keys else None,
            parent_task_id=r["parent_task_id"] if "parent_task_id" in keys else None,
            created_at=r["created_at"],
            updated_at=r["updated_at"],
            completed_at=r["completed_at"],
        )

    async def get_task(self, task_id: str) -> Optional[TaskRecord]:
        async with self.conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)) as cur:
            row = await cur.fetchone()
            return self._row_to_task(row) if row else None

    async def get_task_by_idempotency_key(self, idempotency_key: str) -> Optional[TaskRecord]:
        async with self.conn.execute(
            "SELECT * FROM tasks WHERE idempotency_key = ? LIMIT 1",
            (idempotency_key,),
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_task(row) if row else None

    async def list_tasks(self, limit: int = 30) -> List[TaskRecord]:
        async with self.conn.execute(
            "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)
        ) as cur:
            rows = await cur.fetchall()
            return [self._row_to_task(r) for r in rows]

    async def list_active_tasks(self, limit: int = 50) -> List[TaskRecord]:
        async with self.conn.execute(
            """
            SELECT * FROM tasks
            WHERE status IN ('queued', 'thinking', 'planning', 'executing', 'waiting_for_approval')
            ORDER BY updated_at DESC LIMIT ?
            """,
            (limit,),
        ) as cur:
            rows = await cur.fetchall()
            return [self._row_to_task(r) for r in rows]

    async def touch_task_heartbeat(self, task_id: str, worker_instance_id: str) -> None:
        now = utc_now_iso()
        await self.conn.execute(
            """
            UPDATE tasks SET last_heartbeat_at = ?, updated_at = ?
            WHERE id = ? AND worker_instance_id = ?
              AND status IN ('queued', 'thinking', 'planning', 'executing')
            """,
            (now, now, task_id, worker_instance_id),
        )
        await self.conn.commit()

    async def mark_interrupted_tasks(self, current_worker_id: str) -> int:
        """
        Detect tasks owned by a previous process (or active without live worker) on startup
        and transition active states to `interrupted` while preserving pending approvals.
        """
        now = utc_now_iso()
        async with self.conn.execute(
            """
            SELECT id FROM tasks
            WHERE status IN ('queued', 'thinking', 'planning', 'executing')
              AND (worker_instance_id IS NULL OR worker_instance_id != ?)
            """,
            (current_worker_id,),
        ) as cur:
            rows = await cur.fetchall()
        count = 0
        msg = "Backend restarted while task was active; marked interrupted (uncertain external actions will not auto-replay)."
        for row in rows:
            await self.conn.execute(
                """
                UPDATE tasks SET
                    status = 'interrupted',
                    error = ?,
                    updated_at = ?,
                    completed_at = ?
                WHERE id = ?
                """,
                (msg, now, now, row["id"]),
            )
            count += 1
        if count:
            await self.conn.commit()
        return count

    # --- Approvals & Execution Idempotency ---

    async def create_approval(
        self,
        task_id: str,
        conversation_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        action_hash: str,
        reason: str,
        *,
        context: Optional[Dict[str, Any]] = None,
        execution_idempotency_key: Optional[str] = None,
    ) -> ApprovalRecord:
        aid = str(uuid.uuid4())
        now = utc_now_iso()
        ctx_json = json.dumps(context or {}, sort_keys=True)
        await self.conn.execute(
            """
            INSERT INTO approvals (
                id, task_id, conversation_id, tool_name, arguments_json,
                action_hash, context_json, execution_idempotency_key,
                status, reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                aid,
                task_id,
                conversation_id,
                tool_name,
                json.dumps(arguments, sort_keys=True),
                action_hash,
                ctx_json,
                execution_idempotency_key,
                ApprovalStatus.PENDING.value,
                reason,
                now,
            ),
        )
        await self.conn.commit()
        return ApprovalRecord(
            id=aid,
            task_id=task_id,
            conversation_id=conversation_id,
            tool_name=tool_name,
            arguments=arguments,
            action_hash=action_hash,
            context=context or {},
            execution_idempotency_key=execution_idempotency_key,
            status=ApprovalStatus.PENDING,
            reason=reason,
            created_at=now,
        )

    def _row_to_approval(self, r: aiosqlite.Row) -> ApprovalRecord:
        keys = r.keys()
        return ApprovalRecord(
            id=r["id"],
            task_id=r["task_id"],
            conversation_id=r["conversation_id"],
            tool_name=r["tool_name"],
            arguments=json.loads(r["arguments_json"] or "{}"),
            action_hash=r["action_hash"],
            context=json.loads(r["context_json"] or "{}") if "context_json" in keys else {},
            execution_idempotency_key=r["execution_idempotency_key"] if "execution_idempotency_key" in keys else None,
            status=ApprovalStatus(r["status"]),
            reason=r["reason"],
            decided_by=r["decided_by"],
            created_at=r["created_at"],
            decided_at=r["decided_at"],
        )

    async def get_approval(self, approval_id: str) -> Optional[ApprovalRecord]:
        async with self.conn.execute(
            "SELECT * FROM approvals WHERE id = ?", (approval_id,)
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_approval(row) if row else None

    async def list_approvals(
        self, status: Optional[ApprovalStatus] = None, limit: int = 30
    ) -> List[ApprovalRecord]:
        if status is not None:
            query = "SELECT * FROM approvals WHERE status = ? ORDER BY created_at DESC LIMIT ?"
            params: tuple[Any, ...] = (status.value, limit)
        else:
            query = "SELECT * FROM approvals ORDER BY created_at DESC LIMIT ?"
            params = (limit,)
        async with self.conn.execute(query, params) as cur:
            rows = await cur.fetchall()
            return [self._row_to_approval(r) for r in rows]

    async def decide_approval(
        self, approval_id: str, status: ApprovalStatus, decided_by: str
    ) -> Optional[ApprovalRecord]:
        now = utc_now_iso()
        await self.conn.execute(
            """
            UPDATE approvals SET status = ?, decided_by = ?, decided_at = ?
            WHERE id = ? AND status = 'pending'
            """,
            (status.value, decided_by, now, approval_id),
        )
        await self.conn.commit()
        return await self.get_approval(approval_id)

    def _row_to_tool_exec(self, r: aiosqlite.Row) -> ToolExecutionRecord:
        return ToolExecutionRecord(
            idempotency_key=r["idempotency_key"],
            task_id=r["task_id"],
            approval_id=r["approval_id"],
            tool_name=r["tool_name"],
            action_hash=r["action_hash"],
            status=r["status"],
            result=json.loads(r["result_json"]) if r["result_json"] else None,
            error=r["error"],
            created_at=r["created_at"],
            completed_at=r["completed_at"],
        )

    async def get_tool_execution(self, idempotency_key: str) -> Optional[ToolExecutionRecord]:
        async with self.conn.execute(
            "SELECT * FROM tool_executions WHERE idempotency_key = ?",
            (idempotency_key,),
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_tool_exec(row) if row else None

    async def try_acquire_tool_execution(
        self,
        *,
        idempotency_key: str,
        task_id: str,
        approval_id: Optional[str],
        tool_name: str,
        action_hash: str,
    ) -> tuple[bool, Optional[ToolExecutionRecord]]:
        """Atomically acquire idempotency lock in SQLite so external side effects cannot run twice."""
        now = utc_now_iso()
        cur = await self.conn.execute(
            """
            INSERT INTO tool_executions (
                idempotency_key, task_id, approval_id, tool_name, action_hash, status, created_at
            ) VALUES (?, ?, ?, ?, ?, 'in_progress', ?)
            ON CONFLICT(idempotency_key) DO NOTHING
            """,
            (idempotency_key, task_id, approval_id, tool_name, action_hash, now),
        )
        await self.conn.commit()
        if cur.rowcount == 1:
            return True, None
        existing = await self.get_tool_execution(idempotency_key)
        return False, existing

    async def complete_tool_execution(
        self,
        idempotency_key: str,
        *,
        status: str,
        result: Optional[Any] = None,
        error: Optional[str] = None,
    ) -> None:
        now = utc_now_iso()
        res_json = json.dumps(result) if result is not None else None
        await self.conn.execute(
            """
            UPDATE tool_executions SET status = ?, result_json = ?, error = ?, completed_at = ?
            WHERE idempotency_key = ?
            """,
            (status, res_json, error, now, idempotency_key),
        )
        await self.conn.commit()

    # --- Memories ---

    def _row_to_memory(self, r: aiosqlite.Row) -> MemoryRecord:
        keys = r.keys()
        return MemoryRecord(
            id=r["id"],
            category=MemoryCategory(r["category"]),
            content=r["content"],
            importance=r["importance"],
            expires_at=r["expires_at"],
            source=r["source"] if "source" in keys and r["source"] else "user",
            status=r["status"] if "status" in keys and r["status"] else "active",
            superseded_by=r["superseded_by"] if "superseded_by" in keys else None,
            conflict_note=r["conflict_note"] if "conflict_note" in keys else None,
            created_at=r["created_at"],
            updated_at=r["updated_at"],
        )

    async def add_memory(
        self,
        category: MemoryCategory,
        content: str,
        importance: int = 5,
        expires_at: Optional[str] = None,
        embedding: Optional[List[float]] = None,
        source: str = "user",
        status: str = "active",
    ) -> MemoryRecord:
        # Duplicate check among active memories (exact content match)
        async with self.conn.execute(
            "SELECT * FROM memories WHERE content = ? AND COALESCE(status, 'active') = 'active' LIMIT 1",
            (content,),
        ) as cur:
            existing = await cur.fetchone()
            if existing:
                return self._row_to_memory(existing)

        mid = str(uuid.uuid4())
        now = utc_now_iso()
        emb_json = json.dumps(embedding) if embedding is not None else None
        await self.conn.execute(
            """
            INSERT INTO memories (
                id, category, content, importance, expires_at, embedding_json,
                source, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (mid, category.value, content, importance, expires_at, emb_json, source, status, now, now),
        )
        await self.conn.commit()
        return MemoryRecord(
            id=mid,
            category=category,
            content=content,
            importance=importance,
            expires_at=expires_at,
            source=source,
            status=status,
            created_at=now,
            updated_at=now,
        )

    async def get_memory(self, memory_id: str) -> Optional[MemoryRecord]:
        async with self.conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_memory(row) if row else None

    async def delete_memory(self, memory_id: str) -> bool:
        cur = await self.conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        await self.conn.commit()
        return cur.rowcount > 0

    async def mark_memory_superseded(
        self,
        memory_id: str,
        *,
        superseded_by: str,
        conflict_note: str,
    ) -> None:
        now = utc_now_iso()
        await self.conn.execute(
            """
            UPDATE memories SET status = 'superseded', superseded_by = ?, conflict_note = ?, updated_at = ?
            WHERE id = ?
            """,
            (superseded_by, conflict_note, now, memory_id),
        )
        await self.conn.commit()

    async def restore_memory(self, memory_id: str) -> Optional[MemoryRecord]:
        now = utc_now_iso()
        await self.conn.execute(
            """
            UPDATE memories SET status = 'active', superseded_by = NULL, updated_at = ?
            WHERE id = ?
            """,
            (now, memory_id),
        )
        await self.conn.commit()
        return await self.get_memory(memory_id)

    async def prune_expired_memories(self) -> int:
        now = utc_now_iso()
        cur = await self.conn.execute(
            """
            UPDATE memories SET status = 'expired', updated_at = ?
            WHERE expires_at IS NOT NULL AND expires_at <= ?
              AND COALESCE(status, 'active') = 'active'
            """,
            (now, now),
        )
        await self.conn.commit()
        return int(cur.rowcount or 0)

    async def list_memories_with_embeddings(
        self, limit: int = 200, *, include_inactive: bool = False
    ) -> List[tuple[MemoryRecord, Optional[List[float]]]]:
        sql = (
            "SELECT * FROM memories ORDER BY importance DESC, updated_at DESC LIMIT ?"
            if include_inactive
            else "SELECT * FROM memories WHERE COALESCE(status, 'active') = 'active' ORDER BY importance DESC, updated_at DESC LIMIT ?"
        )
        async with self.conn.execute(sql, (limit,)) as cur:
            rows = await cur.fetchall()
            out: List[tuple[MemoryRecord, Optional[List[float]]]] = []
            for r in rows:
                out.append((self._row_to_memory(r), json.loads(r["embedding_json"]) if r["embedding_json"] else None))
            return out

    async def update_memory_embedding(self, memory_id: str, embedding: List[float]) -> None:
        await self.conn.execute(
            "UPDATE memories SET embedding_json = ? WHERE id = ?",
            (json.dumps(embedding), memory_id),
        )
        await self.conn.commit()

    async def list_memories(
        self,
        query: Optional[str] = None,
        limit: int = 50,
        *,
        include_inactive: bool = False,
    ) -> List[MemoryRecord]:
        status_clause = "" if include_inactive else "COALESCE(status, 'active') = 'active'"
        if query:
            where = f"({status_clause} AND content LIKE ?)" if status_clause else "content LIKE ?"
            sql = f"SELECT * FROM memories WHERE {where} ORDER BY importance DESC, updated_at DESC LIMIT ?"
            params: tuple[Any, ...] = (f"%{query}%", limit)
        else:
            where = f"WHERE {status_clause}" if status_clause else ""
            sql = f"SELECT * FROM memories {where} ORDER BY importance DESC, updated_at DESC LIMIT ?"
            params = (limit,)
        async with self.conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
            return [self._row_to_memory(r) for r in rows]

    # --- Audit Logs ---

    async def add_audit_log(
        self,
        *,
        actor: str,
        action: str,
        decision: str,
        outcome: str,
        tool_name: Optional[str] = None,
        permission_level: Optional[int] = None,
        parameters: Optional[Dict[str, Any]] = None,
        action_hash: Optional[str] = None,
        details: Optional[str] = None,
    ) -> AuditLogRecord:
        aid = str(uuid.uuid4())
        now = utc_now_iso()
        params_json = json.dumps(parameters or {}, sort_keys=True)
        await self.conn.execute(
            """
            INSERT INTO audit_logs (
                id, timestamp, actor, action, tool_name, permission_level,
                parameters_json, action_hash, decision, outcome, details
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                aid,
                now,
                actor,
                action,
                tool_name,
                permission_level,
                params_json,
                action_hash,
                decision,
                outcome,
                details,
            ),
        )
        await self.conn.commit()
        return AuditLogRecord(
            id=aid,
            timestamp=now,
            actor=actor,
            action=action,
            tool_name=tool_name,
            permission_level=permission_level,
            parameters=parameters or {},
            action_hash=action_hash,
            decision=decision,
            outcome=outcome,
            details=details,
        )

    async def list_audit_logs(self, limit: int = 50) -> List[AuditLogRecord]:
        async with self.conn.execute(
            "SELECT * FROM audit_logs ORDER BY timestamp DESC LIMIT ?", (limit,)
        ) as cur:
            rows = await cur.fetchall()
            return [
                AuditLogRecord(
                    id=r["id"],
                    timestamp=r["timestamp"],
                    actor=r["actor"],
                    action=r["action"],
                    tool_name=r["tool_name"],
                    permission_level=r["permission_level"],
                    parameters=json.loads(r["parameters_json"] or "{}"),
                    action_hash=r["action_hash"],
                    decision=r["decision"],
                    outcome=r["outcome"],
                    details=r["details"],
                )
                for r in rows
            ]

    # --- Settings ---

    async def get_setting(self, key: str) -> Optional[Any]:
        async with self.conn.execute(
            "SELECT value_json FROM settings WHERE key = ?", (key,)
        ) as cur:
            row = await cur.fetchone()
            return json.loads(row["value_json"]) if row else None

    async def set_setting(self, key: str, value: Any) -> None:
        now = utc_now_iso()
        await self.conn.execute(
            """
            INSERT INTO settings (key, value_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
            """,
            (key, json.dumps(value), now),
        )
        await self.conn.commit()

    # --- Documents & Vector Chunks (RAG) ---

    def _row_to_document(self, r: aiosqlite.Row) -> DocumentRecord:
        return DocumentRecord(
            id=r["id"],
            file_path=r["file_path"],
            file_name=r["file_name"],
            file_hash=r["file_hash"],
            file_size=r["file_size"],
            chunk_count=r["chunk_count"],
            embedding_model=r["embedding_model"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
        )

    async def get_document_by_path(self, file_path: str) -> Optional[DocumentRecord]:
        async with self.conn.execute(
            "SELECT * FROM documents WHERE file_path = ?", (file_path,)
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_document(row) if row else None

    async def upsert_document_with_chunks(
        self,
        *,
        file_path: str,
        file_name: str,
        file_hash: str,
        file_size: int,
        embedding_model: str,
        chunks: List[Dict[str, Any]],
    ) -> DocumentRecord:
        now = utc_now_iso()
        existing = await self.get_document_by_path(file_path)
        if existing:
            doc_id = existing.id
            created_at = existing.created_at
            await self.conn.execute(
                "DELETE FROM document_chunks WHERE document_id = ?", (doc_id,)
            )
            await self.conn.execute(
                """
                UPDATE documents SET
                    file_name = ?, file_hash = ?, file_size = ?, chunk_count = ?,
                    embedding_model = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    file_name,
                    file_hash,
                    file_size,
                    len(chunks),
                    embedding_model,
                    now,
                    doc_id,
                ),
            )
        else:
            doc_id = str(uuid.uuid4())
            created_at = now
            await self.conn.execute(
                """
                INSERT INTO documents (
                    id, file_path, file_name, file_hash, file_size,
                    chunk_count, embedding_model, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    file_path,
                    file_name,
                    file_hash,
                    file_size,
                    len(chunks),
                    embedding_model,
                    created_at,
                    now,
                ),
            )

        for idx, ch in enumerate(chunks):
            cid = str(uuid.uuid4())
            await self.conn.execute(
                """
                INSERT INTO document_chunks (
                    id, document_id, chunk_index, content, embedding_json, token_estimate, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    doc_id,
                    idx,
                    ch["content"],
                    json.dumps(ch["embedding"]),
                    ch.get("token_estimate", 0),
                    now,
                ),
            )
        await self.conn.commit()
        return DocumentRecord(
            id=doc_id,
            file_path=file_path,
            file_name=file_name,
            file_hash=file_hash,
            file_size=file_size,
            chunk_count=len(chunks),
            embedding_model=embedding_model,
            created_at=created_at,
            updated_at=now,
        )

    async def list_documents(self, limit: int = 100) -> List[DocumentRecord]:
        async with self.conn.execute(
            "SELECT * FROM documents ORDER BY updated_at DESC LIMIT ?", (limit,)
        ) as cur:
            rows = await cur.fetchall()
            return [self._row_to_document(r) for r in rows]

    async def delete_document(self, document_id: str) -> bool:
        cur = await self.conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        await self.conn.commit()
        return cur.rowcount > 0

    async def list_all_chunks_with_docs(self) -> List[Dict[str, Any]]:
        async with self.conn.execute(
            """
            SELECT c.id AS chunk_id, c.document_id, c.chunk_index, c.content, c.embedding_json,
                   d.file_name, d.file_path, d.embedding_model
            FROM document_chunks c
            JOIN documents d ON d.id = c.document_id
            """
        ) as cur:
            rows = await cur.fetchall()
            return [
                {
                    "chunk_id": r["chunk_id"],
                    "document_id": r["document_id"],
                    "chunk_index": r["chunk_index"],
                    "content": r["content"],
                    "embedding": json.loads(r["embedding_json"]),
                    "file_name": r["file_name"],
                    "file_path": r["file_path"],
                    "embedding_model": r["embedding_model"],
                }
                for r in rows
            ]

    # --- Reminders ---

    def _row_to_reminder(self, r: aiosqlite.Row) -> ReminderRecord:
        return ReminderRecord(
            id=r["id"],
            title=r["title"],
            notes=r["notes"],
            due_at=r["due_at"],
            recurrence=r["recurrence"],
            status=ReminderStatus(r["status"]),
            created_at=r["created_at"],
            triggered_at=r["triggered_at"],
        )

    async def create_reminder(
        self,
        *,
        title: str,
        due_at: str,
        notes: str = "",
        recurrence: str = "none",
    ) -> ReminderRecord:
        rid = str(uuid.uuid4())
        now = utc_now_iso()
        await self.conn.execute(
            """
            INSERT INTO reminders (id, title, notes, due_at, recurrence, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (rid, title, notes, due_at, recurrence, ReminderStatus.PENDING.value, now),
        )
        await self.conn.commit()
        return ReminderRecord(
            id=rid,
            title=title,
            notes=notes,
            due_at=due_at,
            recurrence=recurrence,
            status=ReminderStatus.PENDING,
            created_at=now,
        )

    async def list_reminders(
        self, status: Optional[ReminderStatus] = None, limit: int = 50
    ) -> List[ReminderRecord]:
        if status is not None:
            sql = "SELECT * FROM reminders WHERE status = ? ORDER BY due_at ASC LIMIT ?"
            params: tuple[Any, ...] = (status.value, limit)
        else:
            sql = "SELECT * FROM reminders ORDER BY due_at ASC LIMIT ?"
            params = (limit,)
        async with self.conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
            return [self._row_to_reminder(r) for r in rows]

    async def update_reminder_status(
        self,
        reminder_id: str,
        status: ReminderStatus,
        triggered_at: Optional[str] = None,
        next_due_at: Optional[str] = None,
    ) -> Optional[ReminderRecord]:
        if next_due_at is not None:
            await self.conn.execute(
                "UPDATE reminders SET status = ?, triggered_at = ?, due_at = ? WHERE id = ?",
                (status.value, triggered_at, next_due_at, reminder_id),
            )
        else:
            await self.conn.execute(
                "UPDATE reminders SET status = ?, triggered_at = COALESCE(?, triggered_at) WHERE id = ?",
                (status.value, triggered_at, reminder_id),
            )
        await self.conn.commit()
        async with self.conn.execute("SELECT * FROM reminders WHERE id = ?", (reminder_id,)) as cur:
            row = await cur.fetchone()
            return self._row_to_reminder(row) if row else None

    async def delete_reminder(self, reminder_id: str) -> bool:
        cur = await self.conn.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))
        await self.conn.commit()
        return cur.rowcount > 0

    # --- Notifications ---

    async def add_notification(
        self, *, kind: str, title: str, message: str
    ) -> NotificationRecord:
        nid = str(uuid.uuid4())
        now = utc_now_iso()
        await self.conn.execute(
            """
            INSERT INTO notifications (id, kind, title, message, is_read, created_at)
            VALUES (?, ?, ?, ?, 0, ?)
            """,
            (nid, kind, title, message, now),
        )
        await self.conn.commit()
        return NotificationRecord(
            id=nid, kind=kind, title=title, message=message, is_read=False, created_at=now
        )

    async def list_notifications(
        self, unread_only: bool = False, limit: int = 30
    ) -> List[NotificationRecord]:
        sql = (
            "SELECT * FROM notifications WHERE is_read = 0 ORDER BY created_at DESC LIMIT ?"
            if unread_only
            else "SELECT * FROM notifications ORDER BY created_at DESC LIMIT ?"
        )
        async with self.conn.execute(sql, (limit,)) as cur:
            rows = await cur.fetchall()
            return [
                NotificationRecord(
                    id=r["id"],
                    kind=r["kind"],
                    title=r["title"],
                    message=r["message"],
                    is_read=bool(r["is_read"]),
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    async def mark_notification_read(self, notification_id: str) -> bool:
        cur = await self.conn.execute(
            "UPDATE notifications SET is_read = 1 WHERE id = ?", (notification_id,)
        )
        await self.conn.commit()
        return cur.rowcount > 0

    # --- Scheduled Jobs ---

    def _row_to_job(self, r: aiosqlite.Row) -> ScheduledJobRecord:
        return ScheduledJobRecord(
            id=r["id"],
            name=r["name"],
            job_type=r["job_type"],
            interval_minutes=r["interval_minutes"],
            payload=json.loads(r["payload_json"] or "{}"),
            enabled=bool(r["enabled"]),
            last_run_at=r["last_run_at"],
            next_run_at=r["next_run_at"],
            created_at=r["created_at"],
        )

    async def create_scheduled_job(
        self,
        *,
        name: str,
        job_type: str,
        interval_minutes: int,
        payload: Dict[str, Any],
        next_run_at: str,
        enabled: bool = True,
    ) -> ScheduledJobRecord:
        jid = str(uuid.uuid4())
        now = utc_now_iso()
        await self.conn.execute(
            """
            INSERT INTO scheduled_jobs (
                id, name, job_type, interval_minutes, payload_json, enabled, next_run_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                jid,
                name,
                job_type,
                interval_minutes,
                json.dumps(payload),
                1 if enabled else 0,
                next_run_at,
                now,
            ),
        )
        await self.conn.commit()
        return ScheduledJobRecord(
            id=jid,
            name=name,
            job_type=job_type,
            interval_minutes=interval_minutes,
            payload=payload,
            enabled=enabled,
            last_run_at=None,
            next_run_at=next_run_at,
            created_at=now,
        )

    async def list_scheduled_jobs(self) -> List[ScheduledJobRecord]:
        async with self.conn.execute(
            "SELECT * FROM scheduled_jobs ORDER BY created_at DESC"
        ) as cur:
            rows = await cur.fetchall()
            return [self._row_to_job(r) for r in rows]

    async def update_scheduled_job_run(
        self, job_id: str, *, last_run_at: str, next_run_at: str
    ) -> None:
        await self.conn.execute(
            "UPDATE scheduled_jobs SET last_run_at = ?, next_run_at = ? WHERE id = ?",
            (last_run_at, next_run_at, job_id),
        )
        await self.conn.commit()

    async def delete_scheduled_job(self, job_id: str) -> bool:
        cur = await self.conn.execute("DELETE FROM scheduled_jobs WHERE id = ?", (job_id,))
        await self.conn.commit()
        return cur.rowcount > 0

    # --- Workspace Projects & Dev Runs ---

    def _row_to_project(self, r: aiosqlite.Row) -> WorkspaceProjectRecord:
        return WorkspaceProjectRecord(
            id=r["id"],
            name=r["name"],
            root_path=r["root_path"],
            description=r["description"],
            autonomy_mode=r["autonomy_mode"],
            private_local_only=bool(r["private_local_only"]),
            status=r["status"],
            last_test_status=r["last_test_status"],
            last_test_summary=r["last_test_summary"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
        )

    async def create_workspace_project(
        self,
        *,
        name: str,
        root_path: str,
        description: str = "",
        autonomy_mode: str = "authorized_workspace",
        private_local_only: bool = True,
    ) -> WorkspaceProjectRecord:
        existing = await self.get_workspace_project_by_name(name)
        if existing:
            return existing
        pid = str(uuid.uuid4())
        now = utc_now_iso()
        await self.conn.execute(
            """
            INSERT INTO workspace_projects (
                id, name, root_path, description, autonomy_mode, private_local_only,
                status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?)
            """,
            (
                pid,
                name,
                root_path,
                description,
                autonomy_mode,
                1 if private_local_only else 0,
                now,
                now,
            ),
        )
        await self.conn.commit()
        return WorkspaceProjectRecord(
            id=pid,
            name=name,
            root_path=root_path,
            description=description,
            autonomy_mode=autonomy_mode,
            private_local_only=private_local_only,
            status="active",
            created_at=now,
            updated_at=now,
        )

    async def get_workspace_project(
        self, project_id: str
    ) -> Optional[WorkspaceProjectRecord]:
        async with self.conn.execute(
            "SELECT * FROM workspace_projects WHERE id = ?", (project_id,)
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_project(row) if row else None

    async def get_workspace_project_by_name(
        self, name: str
    ) -> Optional[WorkspaceProjectRecord]:
        async with self.conn.execute(
            "SELECT * FROM workspace_projects WHERE name = ?", (name,)
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_project(row) if row else None

    async def get_workspace_project_by_path(
        self, root_path: str
    ) -> Optional[WorkspaceProjectRecord]:
        async with self.conn.execute(
            "SELECT * FROM workspace_projects WHERE root_path = ?", (root_path,)
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_project(row) if row else None

    async def list_workspace_projects(
        self, limit: int = 50
    ) -> List[WorkspaceProjectRecord]:
        async with self.conn.execute(
            "SELECT * FROM workspace_projects ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ) as cur:
            rows = await cur.fetchall()
            return [self._row_to_project(r) for r in rows]

    async def update_workspace_project(
        self,
        project_id: str,
        *,
        autonomy_mode: Optional[str] = None,
        private_local_only: Optional[bool] = None,
        description: Optional[str] = None,
        last_test_status: Optional[str] = None,
        last_test_summary: Optional[str] = None,
    ) -> Optional[WorkspaceProjectRecord]:
        existing = await self.get_workspace_project(project_id)
        if not existing:
            return None
        now = utc_now_iso()
        await self.conn.execute(
            """
            UPDATE workspace_projects SET
                autonomy_mode = ?, private_local_only = ?, description = ?,
                last_test_status = ?, last_test_summary = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                autonomy_mode if autonomy_mode is not None else existing.autonomy_mode,
                1
                if (
                    private_local_only
                    if private_local_only is not None
                    else existing.private_local_only
                )
                else 0,
                description if description is not None else existing.description,
                last_test_status
                if last_test_status is not None
                else existing.last_test_status,
                last_test_summary
                if last_test_summary is not None
                else existing.last_test_summary,
                now,
                project_id,
            ),
        )
        await self.conn.commit()
        return await self.get_workspace_project(project_id)

    def _row_to_dev_run(self, r: aiosqlite.Row) -> DevRunRecord:
        keys = r.keys()
        return DevRunRecord(
            id=r["id"],
            project_id=r["project_id"],
            task_id=r["task_id"],
            goal=r["goal"],
            status=r["status"],
            phase=r["phase"],
            progress=int(r["progress"]) if "progress" in keys and r["progress"] is not None else 0,
            plan=json.loads(r["plan_json"] or "[]"),
            files_modified=json.loads(r["files_modified_json"] or "[]"),
            commands_executed=json.loads(r["commands_executed_json"] or "[]"),
            test_results=json.loads(r["test_results_json"])
            if r["test_results_json"]
            else None,
            app_verified=bool(r["app_verified"]) if "app_verified" in keys else False,
            requires_app_verification=bool(r["requires_app_verification"])
            if "requires_app_verification" in keys
            else False,
            state_snapshot=json.loads(r["state_json"])
            if ("state_json" in keys and r["state_json"])
            else None,
            errors=json.loads(r["errors_json"] or "[]"),
            debug_attempts=r["debug_attempts"],
            summary=r["summary"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
            completed_at=r["completed_at"],
        )

    async def create_dev_run(
        self,
        *,
        project_id: str,
        goal: str,
        task_id: Optional[str] = None,
        run_id: Optional[str] = None,
        status: str = "running",
        phase: str = "planning",
        requires_app_verification: bool = False,
    ) -> DevRunRecord:
        rid = run_id or str(uuid.uuid4())
        now = utc_now_iso()
        await self.conn.execute(
            """
            INSERT INTO dev_runs (
                id, project_id, task_id, goal, status, phase, progress,
                app_verified, requires_app_verification, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?)
            """,
            (
                rid,
                project_id,
                task_id,
                goal,
                status,
                phase,
                1 if requires_app_verification else 0,
                now,
                now,
            ),
        )
        await self.conn.commit()
        return DevRunRecord(
            id=rid,
            project_id=project_id,
            task_id=task_id,
            goal=goal,
            status=status,
            phase=phase,
            progress=0,
            app_verified=False,
            requires_app_verification=requires_app_verification,
            created_at=now,
            updated_at=now,
        )

    async def get_dev_run(self, run_id: str) -> Optional[DevRunRecord]:
        async with self.conn.execute(
            "SELECT * FROM dev_runs WHERE id = ?", (run_id,)
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_dev_run(row) if row else None

    async def get_active_dev_run(self, project_id: str) -> Optional[DevRunRecord]:
        async with self.conn.execute(
            """
            SELECT * FROM dev_runs
            WHERE project_id = ?
              AND status IN ('queued', 'running', 'waiting_for_approval', 'cancelling')
            ORDER BY created_at DESC LIMIT 1
            """,
            (project_id,),
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_dev_run(row) if row else None

    async def get_dev_run_by_task_id(self, task_id: str) -> Optional[DevRunRecord]:
        async with self.conn.execute(
            "SELECT * FROM dev_runs WHERE task_id = ? ORDER BY created_at DESC LIMIT 1",
            (task_id,),
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_dev_run(row) if row else None

    async def mark_interrupted_dev_runs(self) -> int:
        """Mark unfinished queued/running dev runs as 'interrupted' on startup/shutdown."""
        now = utc_now_iso()
        async with self.conn.execute(
            """
            SELECT id, task_id, errors_json FROM dev_runs
            WHERE status IN ('queued', 'running', 'cancelling')
            """
        ) as cur:
            rows = await cur.fetchall()
        count = 0
        for row in rows:
            errs = json.loads(row["errors_json"] or "[]")
            msg = "Backend restarted while development run was active; marked interrupted (never completed)."
            if msg not in errs:
                errs.append(msg)
            await self.conn.execute(
                """
                UPDATE dev_runs SET
                    status = 'interrupted',
                    phase = 'interrupted',
                    errors_json = ?,
                    summary = ?,
                    updated_at = ?,
                    completed_at = ?
                WHERE id = ?
                """,
                (json.dumps(errs), msg, now, now, row["id"]),
            )
            if row["task_id"]:
                await self.conn.execute(
                    """
                    UPDATE tasks SET
                        status = ?,
                        error = ?,
                        updated_at = ?,
                        completed_at = ?
                    WHERE id = ? AND status NOT IN (?, ?)
                    """,
                    (
                        TaskStatus.FAILED.value,
                        msg,
                        now,
                        now,
                        row["task_id"],
                        TaskStatus.COMPLETED.value,
                        TaskStatus.CANCELLED.value,
                    ),
                )
            count += 1
        if count:
            await self.conn.commit()
        return count

    async def list_dev_runs(
        self, project_id: Optional[str] = None, limit: int = 25
    ) -> List[DevRunRecord]:
        if project_id:
            sql = "SELECT * FROM dev_runs WHERE project_id = ? ORDER BY created_at DESC LIMIT ?"
            params: tuple[Any, ...] = (project_id, limit)
        else:
            sql = "SELECT * FROM dev_runs ORDER BY created_at DESC LIMIT ?"
            params = (limit,)
        async with self.conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
            return [self._row_to_dev_run(r) for r in rows]

    async def update_dev_run(
        self,
        run_id: str,
        *,
        status: Optional[str] = None,
        phase: Optional[str] = None,
        progress: Optional[int] = None,
        plan: Optional[List[str]] = None,
        files_modified: Optional[List[str]] = None,
        commands_executed: Optional[List[Dict[str, Any]]] = None,
        test_results: Optional[Dict[str, Any]] = None,
        app_verified: Optional[bool] = None,
        requires_app_verification: Optional[bool] = None,
        state_snapshot: Optional[Dict[str, Any]] = None,
        errors: Optional[List[str]] = None,
        debug_attempts: Optional[int] = None,
        summary: Optional[str] = None,
        completed_at: Optional[str] = None,
    ) -> Optional[DevRunRecord]:
        existing = await self.get_dev_run(run_id)
        if not existing:
            return None
        now = utc_now_iso()
        await self.conn.execute(
            """
            UPDATE dev_runs SET
                status = ?, phase = ?, progress = ?, plan_json = ?, files_modified_json = ?,
                commands_executed_json = ?, test_results_json = ?, app_verified = ?,
                requires_app_verification = ?, state_json = ?, errors_json = ?,
                debug_attempts = ?, summary = ?, updated_at = ?, completed_at = ?
            WHERE id = ?
            """,
            (
                status if status is not None else existing.status,
                phase if phase is not None else existing.phase,
                progress if progress is not None else existing.progress,
                json.dumps(plan if plan is not None else existing.plan),
                json.dumps(
                    files_modified
                    if files_modified is not None
                    else existing.files_modified
                ),
                json.dumps(
                    commands_executed
                    if commands_executed is not None
                    else existing.commands_executed
                ),
                json.dumps(
                    test_results
                    if test_results is not None
                    else existing.test_results
                )
                if (test_results is not None or existing.test_results is not None)
                else None,
                1 if (app_verified if app_verified is not None else existing.app_verified) else 0,
                1
                if (
                    requires_app_verification
                    if requires_app_verification is not None
                    else existing.requires_app_verification
                )
                else 0,
                json.dumps(
                    state_snapshot
                    if state_snapshot is not None
                    else existing.state_snapshot
                )
                if (state_snapshot is not None or existing.state_snapshot is not None)
                else None,
                json.dumps(errors if errors is not None else existing.errors),
                debug_attempts
                if debug_attempts is not None
                else existing.debug_attempts,
                summary if summary is not None else existing.summary,
                now,
                completed_at
                if completed_at is not None
                else existing.completed_at,
                run_id,
            ),
        )
        await self.conn.commit()
        return await self.get_dev_run(run_id)

    # --- Model Usage Tracking (Hybrid Router Budgets) ---

    async def record_model_usage(
        self, usage_date: str, provider: str, tokens_used: int
    ) -> None:
        await self.conn.execute(
            """
            INSERT INTO model_usage (usage_date, provider, tokens_used, requests_count)
            VALUES (?, ?, ?, 1)
            ON CONFLICT(usage_date, provider) DO UPDATE SET
                tokens_used = model_usage.tokens_used + excluded.tokens_used,
                requests_count = model_usage.requests_count + 1
            """,
            (usage_date, provider, max(0, tokens_used)),
        )
        await self.conn.commit()

    async def get_daily_usage(self, usage_date: str) -> Dict[str, Dict[str, int]]:
        async with self.conn.execute(
            "SELECT provider, tokens_used, requests_count FROM model_usage WHERE usage_date = ?",
            (usage_date,),
        ) as cur:
            rows = await cur.fetchall()
            return {
                r["provider"]: {
                    "tokens_used": int(r["tokens_used"]),
                    "requests_count": int(r["requests_count"]),
                }
                for r in rows
            }
