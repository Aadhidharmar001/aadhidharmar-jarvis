from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import Settings
from app.core.exceptions import SecurityViolationError, ToolExecutionError
from app.database.sqlite import SQLiteDatabase
from app.models.schemas import WorkspaceProjectRecord

_SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".jarvis", ".pytest_cache"}
_REPARSE_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)


def _is_reparse_or_symlink(path: Path) -> bool:
    """Detect POSIX symlinks and Windows NTFS junctions / reparse points."""
    try:
        if os.path.islink(path):
            return True
        if path.exists():
            st = os.lstat(path)
            if os.path.islink(path):
                return True
            attrs = getattr(st, "st_file_attributes", 0)
            if attrs & _REPARSE_ATTR:
                return True
    except OSError:
        return True
    return False


def validate_workspace_path(raw_path: str, base_dir: Path, *, allow_root: bool = False) -> Path:
    """
    Strictly resolve `raw_path` inside `base_dir`, blocking traversal, UNC shares,
    drive-letter escapes, symlinks, and Windows NTFS junctions.
    """
    if raw_path is None or "\x00" in raw_path:
        raise SecurityViolationError("Invalid empty or null-byte workspace path.")

    cleaned = raw_path.strip()
    if not cleaned:
        if allow_root:
            return base_dir.resolve()
        raise SecurityViolationError("Workspace path cannot be empty.")

    if cleaned.startswith("\\\\") or cleaned.startswith("//"):
        raise SecurityViolationError("UNC network paths are prohibited in workspace.")

    base = base_dir.resolve()
    candidate = Path(cleaned)
    if candidate.is_absolute():
        # Must explicitly resolve beneath base
        try:
            rel_parts = candidate.resolve().relative_to(base).parts
        except ValueError as exc:
            raise SecurityViolationError(
                f"Access denied: path '{raw_path}' is outside workspace '{base}'."
            ) from exc
    else:
        rel_parts = Path(cleaned).parts

    # Reject explicit parent traversal before even resolving
    if any(part == ".." for part in rel_parts):
        raise SecurityViolationError(
            f"Access denied: path traversal '..' is prohibited ('{raw_path}')."
        )

    # Walk every component to catch symlinks and Windows NTFS junctions
    cur = base
    if _is_reparse_or_symlink(cur):
        raise SecurityViolationError("Workspace root cannot be a symlink or junction.")
    for part in rel_parts:
        if part in ("", "."):
            continue
        cur = cur / part
        if _is_reparse_or_symlink(cur):
            raise SecurityViolationError(
                f"Access denied: symlink or Windows junction detected at '{cur.name}'."
            )

    resolved = (base / Path(*[p for p in rel_parts if p not in ("", ".")])).resolve()
    if resolved != base and not resolved.is_relative_to(base):
        raise SecurityViolationError(
            f"Access denied: resolved path '{resolved}' escapes workspace."
        )
    if not allow_root and resolved == base:
        raise SecurityViolationError("Operation requires a file path inside the project, not project root.")

    # Protect internal metadata, git hooks/config, and virtualenv internals from file-tool tampering
    for protected in (".jarvis", ".git", ".venv"):
        prot_path = (base / protected).resolve()
        if resolved == prot_path or resolved.is_relative_to(prot_path):
            raise SecurityViolationError(
                f"Direct access or modification inside protected directory '{protected}' is blocked."
            )

    return resolved


def sanitize_project_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "-", (name or "").strip()).strip(".-")
    if not cleaned or cleaned in {".", ".."}:
        raise SecurityViolationError("Invalid project name.")
    return cleaned[:64]


def apply_unified_diff_text(original: str, diff_text: str) -> str:
    """Apply a unified diff (`@@ -a,b +c,d @@`) safely in pure Python."""
    orig_lines = original.splitlines(keepends=True)
    diff_lines = diff_text.splitlines(keepends=True)
    hunks: List[Tuple[int, List[str]]] = []
    idx = 0
    hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

    while idx < len(diff_lines):
        line = diff_lines[idx]
        if line.startswith(("---", "+++")):
            idx += 1
            continue
        m = hunk_re.match(line)
        if not m:
            idx += 1
            continue
        old_start = max(1, int(m.group(1)))
        idx += 1
        hunk_body: List[str] = []
        while idx < len(diff_lines) and not diff_lines[idx].startswith("@@"):
            if diff_lines[idx].startswith("\\ No newline at end of file"):
                idx += 1
                continue
            hunk_body.append(diff_lines[idx])
            idx += 1
        hunks.append((old_start, hunk_body))

    if not hunks:
        raise ToolExecutionError("Invalid unified diff: no @@ hunk headers found.")

    result: List[str] = []
    cursor = 0
    for old_start, body in hunks:
        target_idx = old_start - 1
        if target_idx < cursor or target_idx > len(orig_lines):
            raise ToolExecutionError(f"Unified diff hunk at line {old_start} is out of bounds.")
        result.extend(orig_lines[cursor:target_idx])
        pos = target_idx
        for hline in body:
            if not hline:
                continue
            prefix = hline[0]
            content = hline[1:]
            if prefix == " ":
                if pos >= len(orig_lines) or orig_lines[pos].rstrip("\r\n") != content.rstrip("\r\n"):
                    raise ToolExecutionError(
                        f"Unified diff context mismatch near line {pos + 1}."
                    )
                result.append(orig_lines[pos])
                pos += 1
            elif prefix == "-":
                if pos >= len(orig_lines) or orig_lines[pos].rstrip("\r\n") != content.rstrip("\r\n"):
                    raise ToolExecutionError(
                        f"Unified diff deletion mismatch near line {pos + 1}."
                    )
                pos += 1
            elif prefix == "+":
                result.append(content)
            else:
                raise ToolExecutionError(f"Unsupported unified diff line prefix '{prefix}'.")
        cursor = pos

    result.extend(orig_lines[cursor:])
    return "".join(result)


class WorkspaceManager:
    """Secure project workspace manager with checkpoints, diff patching, and metadata."""

    def __init__(self, settings: Settings, db: SQLiteDatabase) -> None:
        self.settings = settings
        self.db = db

    @property
    def workspace_root(self) -> Path:
        root = self.settings.resolved_workspace_root()
        root.mkdir(parents=True, exist_ok=True)
        return root

    async def resolve_project(self, project_name_or_id: str) -> Tuple[WorkspaceProjectRecord, Path]:
        proj = await self.db.get_workspace_project(project_name_or_id)
        if not proj:
            safe = sanitize_project_name(project_name_or_id)
            proj = await self.db.get_workspace_project_by_name(safe)
        if not proj:
            raise ToolExecutionError(f"Project '{project_name_or_id}' not found in workspace.")
        proj_path = Path(proj.root_path).resolve()
        ws_root = self.workspace_root.resolve()
        if proj_path != ws_root and not proj_path.is_relative_to(ws_root):
            raise SecurityViolationError("Project root escapes configured WORKSPACE_ROOT.")
        if _is_reparse_or_symlink(proj_path):
            raise SecurityViolationError("Project root cannot be a symlink or junction.")
        return proj, proj_path

    async def create_project(
        self,
        *,
        name: str,
        description: str = "",
        autonomy_mode: str = "authorized_workspace",
        private_local_only: bool = True,
        init_git: bool = True,
    ) -> WorkspaceProjectRecord:
        safe_name = sanitize_project_name(name)
        proj_dir = validate_workspace_path(safe_name, self.workspace_root)
        proj_dir.mkdir(parents=True, exist_ok=True)
        checkpoints_dir = proj_dir / ".jarvis" / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        meta_file = proj_dir / ".jarvis" / "project.json"
        if not meta_file.exists():
            meta_file.write_text(
                json.dumps(
                    {
                        "name": safe_name,
                        "description": description,
                        "autonomy_mode": autonomy_mode,
                        "private_local_only": private_local_only,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        if init_git and not (proj_dir / ".git").exists():
            git_exe = shutil.which("git")
            if git_exe:
                try:
                    subprocess.run(
                        [git_exe, "init"],
                        cwd=str(proj_dir),
                        capture_output=True,
                        text=True,
                        timeout=10,
                        shell=False,
                    )
                    gitignore = proj_dir / ".gitignore"
                    if not gitignore.exists():
                        gitignore.write_text(
                            ".jarvis/\n.venv/\n__pycache__/\n*.pyc\n.pytest_cache/\n",
                            encoding="utf-8",
                        )
                except Exception:
                    pass

        return await self.db.create_workspace_project(
            name=safe_name,
            root_path=str(proj_dir),
            description=description,
            autonomy_mode=autonomy_mode,
            private_local_only=private_local_only,
        )

    def _save_checkpoint(self, proj_root: Path, target_file: Path) -> Optional[str]:
        if not target_file.is_file():
            return None
        rel = target_file.relative_to(proj_root)
        cid = f"cp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        dest = proj_root / ".jarvis" / "checkpoints" / cid / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target_file, dest)
        return cid

    async def restore_checkpoint(self, project_name: str, checkpoint_id: str) -> Dict[str, Any]:
        _, proj_root = await self.resolve_project(project_name)
        safe_cid = re.sub(r"[^A-Za-z0-9._-]", "", checkpoint_id)
        cp_dir = (proj_root / ".jarvis" / "checkpoints" / safe_cid).resolve()
        cp_base = (proj_root / ".jarvis" / "checkpoints").resolve()
        if not cp_dir.is_relative_to(cp_base) or not cp_dir.is_dir():
            raise ToolExecutionError(f"Checkpoint '{checkpoint_id}' not found.")

        restored: List[str] = []
        for item in cp_dir.rglob("*"):
            if item.is_file():
                rel = item.relative_to(cp_dir)
                target = validate_workspace_path(str(rel), proj_root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
                restored.append(rel.as_posix())
        return {"checkpoint_id": safe_cid, "restored_files": restored}

    async def inspect_tree(self, project_name: str, max_entries: int = 200) -> Dict[str, Any]:
        proj, proj_root = await self.resolve_project(project_name)
        entries: List[Dict[str, Any]] = []
        for item in sorted(proj_root.rglob("*")):
            rel_parts = item.relative_to(proj_root).parts
            if any(part in _SKIP_DIRS for part in rel_parts):
                continue
            if _is_reparse_or_symlink(item):
                continue
            entries.append(
                {
                    "path": item.relative_to(proj_root).as_posix(),
                    "type": "dir" if item.is_dir() else "file",
                    "size": 0 if item.is_dir() else item.stat().st_size,
                }
            )
            if len(entries) >= max_entries:
                break
        return {
            "project": proj.name,
            "autonomy_mode": proj.autonomy_mode,
            "root_path": str(proj_root),
            "entries": entries,
        }

    async def read_file(
        self,
        project_name: str,
        rel_path: str,
        *,
        start_line: int = 1,
        end_line: int = 250,
        max_chars: int = 12000,
    ) -> Dict[str, Any]:
        _, proj_root = await self.resolve_project(project_name)
        target = validate_workspace_path(rel_path, proj_root)
        if not target.is_file():
            raise ToolExecutionError(f"File '{rel_path}' not found in project '{project_name}'.")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        s_idx = max(1, start_line) - 1
        e_idx = min(len(lines), max(s_idx + 1, end_line))
        numbered = [f"{i + 1}: {lines[i]}" for i in range(s_idx, e_idx)]
        content = "\n".join(numbered)[:max_chars]
        return {
            "path": target.relative_to(proj_root).as_posix(),
            "total_lines": len(lines),
            "start_line": s_idx + 1,
            "end_line": e_idx,
            "content": content,
        }

    async def create_directory(self, project_name: str, rel_path: str) -> Dict[str, Any]:
        _, proj_root = await self.resolve_project(project_name)
        target = validate_workspace_path(rel_path, proj_root)
        target.mkdir(parents=True, exist_ok=True)
        return {"created_dir": target.relative_to(proj_root).as_posix()}

    async def write_file(
        self, project_name: str, rel_path: str, content: str
    ) -> Dict[str, Any]:
        _, proj_root = await self.resolve_project(project_name)
        target = validate_workspace_path(rel_path, proj_root)
        cp_id = self._save_checkpoint(proj_root, target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {
            "path": target.relative_to(proj_root).as_posix(),
            "bytes_written": len(content.encode("utf-8")),
            "checkpoint_id": cp_id,
        }

    async def patch_file(
        self,
        project_name: str,
        rel_path: str,
        *,
        search_block: Optional[str] = None,
        replace_block: Optional[str] = None,
        unified_diff: Optional[str] = None,
    ) -> Dict[str, Any]:
        _, proj_root = await self.resolve_project(project_name)
        target = validate_workspace_path(rel_path, proj_root)
        if not target.is_file():
            raise ToolExecutionError(f"Cannot patch missing file '{rel_path}'.")

        original = target.read_text(encoding="utf-8", errors="replace")
        if unified_diff:
            updated = apply_unified_diff_text(original, unified_diff)
            mode = "unified_diff"
        elif search_block is not None and replace_block is not None:
            count = original.count(search_block)
            if count == 0:
                raise ToolExecutionError(
                    f"Patch search_block not found in '{rel_path}'. Read file lines and retry with exact text."
                )
            if count > 1:
                raise ToolExecutionError(
                    f"Patch search_block matched {count} times in '{rel_path}'; include more surrounding context."
                )
            updated = original.replace(search_block, replace_block, 1)
            mode = "search_replace"
        else:
            raise ToolExecutionError(
                "Provide either (search_block and replace_block) or unified_diff."
            )

        cp_id = self._save_checkpoint(proj_root, target)
        target.write_text(updated, encoding="utf-8")
        return {
            "path": target.relative_to(proj_root).as_posix(),
            "mode": mode,
            "checkpoint_id": cp_id,
        }

    async def rename_file(
        self, project_name: str, old_rel_path: str, new_rel_path: str
    ) -> Dict[str, Any]:
        _, proj_root = await self.resolve_project(project_name)
        src = validate_workspace_path(old_rel_path, proj_root)
        dst = validate_workspace_path(new_rel_path, proj_root)
        if not src.exists():
            raise ToolExecutionError(f"Source path '{old_rel_path}' not found.")
        cp_id = self._save_checkpoint(proj_root, src) if src.is_file() else None
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
        return {
            "old_path": old_rel_path,
            "new_path": dst.relative_to(proj_root).as_posix(),
            "checkpoint_id": cp_id,
        }

    async def delete_file(self, project_name: str, rel_path: str) -> Dict[str, Any]:
        _, proj_root = await self.resolve_project(project_name)
        target = validate_workspace_path(rel_path, proj_root)
        if not target.exists():
            raise ToolExecutionError(f"Path '{rel_path}' not found.")
        if target.is_dir():
            shutil.rmtree(target)
            return {"deleted": rel_path, "type": "dir"}
        cp_id = self._save_checkpoint(proj_root, target)
        target.unlink()
        return {"deleted": rel_path, "type": "file", "checkpoint_id": cp_id}
