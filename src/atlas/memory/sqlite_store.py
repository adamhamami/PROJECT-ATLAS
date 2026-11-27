"""SQLite-backed session history and approval-gated durable memory."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from atlas.core.models import ChatMessage, utc_now


class MemoryStore:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=20)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 20000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    project_id TEXT,
                    title TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('system','user','assistant','tool')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_session_time
                    ON messages(session_id, created_at);
                CREATE TABLE IF NOT EXISTS memory_items (
                    memory_id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    scope TEXT NOT NULL DEFAULT 'personal',
                    project_id TEXT,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS memory_proposals (
                    proposal_id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    scope TEXT NOT NULL DEFAULT 'personal',
                    project_id TEXT,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected')),
                    created_at TEXT NOT NULL,
                    decided_at TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                """
            )
            # Additive migrations keep any pre-existing local DB readable.
            for table in ("memory_items", "memory_proposals"):
                columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
                if "scope" not in columns:
                    db.execute(
                        f"ALTER TABLE {table} ADD COLUMN scope TEXT NOT NULL DEFAULT 'personal'"
                    )
                if "project_id" not in columns:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN project_id TEXT")

    def create_session(self, project_id: str | None = None, title: str | None = None) -> str:
        session_id = str(uuid.uuid4())
        now = utc_now()
        with self._connect() as db:
            db.execute(
                "INSERT INTO sessions("
                "session_id,project_id,title,created_at,updated_at) "
                "VALUES(?,?,?,?,?)",
                (session_id, project_id, title, now, now),
            )
        return session_id

    def session_exists(self, session_id: str) -> bool:
        with self._connect() as db:
            row = db.execute("SELECT 1 FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        return row is not None

    def get_session_project_id(self, session_id: str) -> str | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT project_id FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown session: {session_id}")
        return row["project_id"]

    def append_message(self, session_id: str, message: ChatMessage) -> str:
        message_id = str(uuid.uuid4())
        with self._connect() as db:
            exists = db.execute(
                "SELECT 1 FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            if exists is None:
                raise KeyError(f"Unknown session: {session_id}")
            db.execute(
                "INSERT INTO messages("
                "message_id,session_id,role,content,created_at) VALUES(?,?,?,?,?)",
                (message_id, session_id, message.role, message.content, message.created_at),
            )
            db.execute(
                "UPDATE sessions SET updated_at=? WHERE session_id=?", (utc_now(), session_id)
            )
        return message_id

    def list_messages(self, session_id: str, limit: int = 50) -> list[ChatMessage]:
        if limit < 1:
            raise ValueError("limit must be positive")
        with self._connect() as db:
            exists = db.execute(
                "SELECT 1 FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            if exists is None:
                raise KeyError(f"Unknown session: {session_id}")
            rows = db.execute(
                "SELECT role,content,created_at FROM messages WHERE session_id=? "
                "ORDER BY created_at DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [
            ChatMessage(row["role"], row["content"], row["created_at"]) for row in reversed(rows)
        ]

    def propose_memory(
        self,
        category: str,
        content: str,
        source: str,
        metadata: dict[str, Any] | None = None,
        *,
        scope: str = "personal",
        project_id: str | None = None,
    ) -> str:
        if not category.strip() or not content.strip() or not source.strip():
            raise ValueError("category, content and source are required")
        if scope not in {"personal", "project"}:
            raise ValueError("scope must be 'personal' or 'project'")
        if scope == "project" and not (project_id and project_id.strip()):
            raise ValueError("project_id is required for project-scoped memory")
        if scope == "personal" and project_id is not None:
            raise ValueError("project_id is not allowed for personal memory")
        normalized = " ".join(content.casefold().split())
        proposal_id = str(uuid.uuid4())
        with self._connect() as db:
            active_rows = db.execute(
                "SELECT content FROM memory_items WHERE scope=? "
                "AND COALESCE(project_id,'')=COALESCE(?, '')",
                (scope, project_id),
            ).fetchall()
            pending_rows = db.execute(
                "SELECT content FROM memory_proposals WHERE status='pending' "
                "AND scope=? AND COALESCE(project_id,'')=COALESCE(?, '')",
                (scope, project_id),
            ).fetchall()
            existing = [row["content"] for row in (*active_rows, *pending_rows)]
            if any(" ".join(item.casefold().split()) == normalized for item in existing):
                raise ValueError("duplicate memory or pending proposal")
            db.execute(
                "INSERT INTO memory_proposals("
                "proposal_id,category,scope,project_id,content,source,"
                "status,created_at,metadata_json) VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    proposal_id,
                    category.strip(),
                    scope,
                    project_id,
                    content.strip(),
                    source.strip(),
                    "pending",
                    utc_now(),
                    json.dumps(metadata or {}, ensure_ascii=False),
                ),
            )
        return proposal_id

    def decide_memory(self, proposal_id: str, approve: bool) -> str | None:
        now = utc_now()
        with self._connect() as db:
            proposal = db.execute(
                "SELECT * FROM memory_proposals WHERE proposal_id=?", (proposal_id,)
            ).fetchone()
            if proposal is None:
                raise KeyError(f"Unknown memory proposal: {proposal_id}")
            if proposal["status"] != "pending":
                raise ValueError("Memory proposal has already been decided")
            status = "approved" if approve else "rejected"
            db.execute(
                "UPDATE memory_proposals SET status=?,decided_at=? WHERE proposal_id=?",
                (status, now, proposal_id),
            )
            if not approve:
                return None
            memory_id = str(uuid.uuid4())
            db.execute(
                "INSERT INTO memory_items("
                "memory_id,category,scope,project_id,content,source,"
                "created_at,updated_at,metadata_json) VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    memory_id,
                    proposal["category"],
                    proposal["scope"],
                    proposal["project_id"],
                    proposal["content"],
                    proposal["source"],
                    now,
                    now,
                    proposal["metadata_json"],
                ),
            )
            return memory_id

    def list_memories(
        self,
        category: str | None = None,
        *,
        scope: str | None = None,
        project_id: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        values: list[str] = []
        for column, value in (("category", category), ("scope", scope), ("project_id", project_id)):
            if value is not None:
                clauses.append(f"{column}=?")
                values.append(value)
        query = "SELECT * FROM memory_items"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY updated_at DESC"
        with self._connect() as db:
            rows = db.execute(query, values).fetchall()
        return [dict(row) | {"metadata": json.loads(row["metadata_json"])} for row in rows]

    def search_memories(
        self,
        query: str,
        *,
        project_id: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Keyword-overlap retrieval over approved memories; no semantic claim is made."""
        if not 1 <= limit <= 10:
            raise ValueError("limit must be between 1 and 10")
        tokens = {token for token in re.findall(r"[\w-]{2,}", query.casefold())}
        if not tokens:
            return []
        with self._connect() as db:
            if project_id:
                rows = db.execute(
                    "SELECT * FROM memory_items WHERE scope='personal' "
                    "OR (scope='project' AND project_id=?)",
                    (project_id,),
                ).fetchall()
            else:
                rows = db.execute("SELECT * FROM memory_items WHERE scope='personal'").fetchall()
        ranked: list[tuple[int, str, dict[str, Any]]] = []
        for row in rows:
            item = dict(row)
            searchable = " ".join((item["category"], item["content"], item["source"])).casefold()
            matched = tokens.intersection(re.findall(r"[\w-]{2,}", searchable))
            if matched:
                item["metadata"] = json.loads(item["metadata_json"])
                item["match_score"] = len(matched) / len(tokens)
                ranked.append((len(matched), item["updated_at"], item))
        ranked.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        return [entry[2] for entry in ranked[:limit]]

    def list_pending_proposals(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT proposal_id,category,scope,project_id,content,source,"
                "created_at,metadata_json FROM memory_proposals "
                "WHERE status='pending' ORDER BY created_at"
            ).fetchall()
        return [dict(row) | {"metadata": json.loads(row["metadata_json"])} for row in rows]

    def delete_memory(self, memory_id: str) -> None:
        with self._connect() as db:
            cursor = db.execute("DELETE FROM memory_items WHERE memory_id=?", (memory_id,))
            if cursor.rowcount == 0:
                raise KeyError(f"Unknown memory: {memory_id}")

    def backup_to(self, destination: Path | str) -> Path:
        """Create a consistent SQLite backup; refuse to overwrite an existing file."""
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(f"Backup destination already exists: {target}")
        source = sqlite3.connect(self.db_path, timeout=20)
        backup = sqlite3.connect(target)
        try:
            source.backup(backup)
        finally:
            backup.close()
            source.close()
        return target

    @staticmethod
    def restore_from(backup_path: Path | str, destination: Path | str) -> Path:
        """Restore into a new database path; never overwrite an existing database."""
        source_path = Path(backup_path)
        target = Path(destination)
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(f"Restore destination already exists: {target}")
        source = sqlite3.connect(source_path, timeout=20)
        restored = sqlite3.connect(target)
        try:
            source.backup(restored)
        finally:
            restored.close()
            source.close()
        return target
