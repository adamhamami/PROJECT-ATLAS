"""User-approved feedback records; feedback never changes model weights automatically."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from atlas.core.models import utc_now


class FeedbackStore:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.db_path, timeout=20)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA busy_timeout = 20000")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def initialize(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    feedback_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    run_id TEXT,
                    rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5),
                    category TEXT NOT NULL DEFAULT 'general',
                    prompt TEXT NOT NULL DEFAULT '',
                    comment TEXT NOT NULL DEFAULT '',
                    corrected_answer TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL CHECK(status IN ('pending','accepted','rejected')),
                    created_at TEXT NOT NULL,
                    reviewed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_feedback_status_time ON feedback(status, created_at);
                """
            )
            columns = {row[1] for row in db.execute("PRAGMA table_info(feedback)")}
            if "prompt" not in columns:
                db.execute("ALTER TABLE feedback ADD COLUMN prompt TEXT NOT NULL DEFAULT ''")

    def submit(
        self,
        session_id: str,
        rating: int,
        *,
        run_id: str | None = None,
        category: str = "general",
        prompt: str = "",
        comment: str = "",
        corrected_answer: str = "",
    ) -> str:
        if not session_id.strip():
            raise ValueError("session_id is required")
        if not 1 <= rating <= 5:
            raise ValueError("rating must be between 1 and 5")
        if len(prompt) > 20_000 or len(comment) > 4000 or len(corrected_answer) > 8000:
            raise ValueError("feedback text exceeds the configured limit")
        feedback_id = str(uuid.uuid4())
        with self._connect() as db:
            db.execute(
                "INSERT INTO feedback("
                "feedback_id,session_id,run_id,rating,category,prompt,comment,"
                "corrected_answer,status,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    feedback_id,
                    session_id,
                    run_id,
                    rating,
                    category.strip() or "general",
                    prompt.strip(),
                    comment.strip(),
                    corrected_answer.strip(),
                    "pending",
                    utc_now(),
                ),
            )
        return feedback_id

    def list_feedback(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        with self._connect() as db:
            if status:
                rows = db.execute(
                    "SELECT * FROM feedback WHERE status=? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM feedback ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [dict(row) for row in rows]

    def decide(self, feedback_id: str, accept: bool) -> None:
        with self._connect() as db:
            row = db.execute(
                "SELECT status FROM feedback WHERE feedback_id=?", (feedback_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown feedback: {feedback_id}")
            if row["status"] != "pending":
                raise ValueError("Feedback has already been reviewed")
            db.execute(
                "UPDATE feedback SET status=?,reviewed_at=? WHERE feedback_id=?",
                ("accepted" if accept else "rejected", utc_now(), feedback_id),
            )

    def accepted_training_examples(self) -> list[dict[str, str]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT session_id,run_id,category,prompt,comment,corrected_answer FROM feedback "
                "WHERE status='accepted' AND prompt != '' "
                "AND corrected_answer != '' ORDER BY created_at"
            ).fetchall()
        return [
            {
                "instruction": row["prompt"],
                "output": row["corrected_answer"],
                "metadata": json.dumps(
                    {
                        "session_id": row["session_id"],
                        "run_id": row["run_id"],
                        "category": row["category"],
                    }
                ),
            }
            for row in rows
        ]
