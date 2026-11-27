"""Durable workflow-run state and event history for the local orchestrator."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from atlas.core.models import ExecutionState, utc_now

_ALLOWED_TRANSITIONS: dict[ExecutionState, set[ExecutionState]] = {
    ExecutionState.RECEIVED: {ExecutionState.UNDERSTANDING, ExecutionState.FAILED},
    ExecutionState.UNDERSTANDING: {ExecutionState.RETRIEVING, ExecutionState.FAILED},
    ExecutionState.RETRIEVING: {
        ExecutionState.PLANNING,
        ExecutionState.EXECUTING,
        ExecutionState.FAILED,
    },
    ExecutionState.PLANNING: {
        ExecutionState.WAITING_APPROVAL,
        ExecutionState.EXECUTING,
        ExecutionState.FAILED,
    },
    ExecutionState.WAITING_APPROVAL: {ExecutionState.EXECUTING, ExecutionState.FAILED},
    ExecutionState.EXECUTING: {
        ExecutionState.WAITING_APPROVAL,
        ExecutionState.VERIFYING,
        ExecutionState.FAILED,
    },
    ExecutionState.VERIFYING: {
        ExecutionState.EXECUTING,
        ExecutionState.COMPLETED,
        ExecutionState.FAILED,
    },
    ExecutionState.COMPLETED: set(),
    ExecutionState.FAILED: set(),
}


class ExecutionStore:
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
                CREATE TABLE IF NOT EXISTS workflow_runs (
                    run_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    project_id TEXT,
                    state TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    error_type TEXT,
                    error_message TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS workflow_events (
                    event_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
                    from_state TEXT,
                    to_state TEXT NOT NULL,
                    event TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_workflow_runs_session_time
                    ON workflow_runs(session_id, started_at);
                CREATE INDEX IF NOT EXISTS idx_workflow_events_run_time
                    ON workflow_events(run_id, created_at);
                """
            )

    def start_run(self, session_id: str, project_id: str | None = None) -> str:
        run_id = str(uuid.uuid4())
        now = utc_now()
        with self._connect() as db:
            db.execute(
                "INSERT INTO workflow_runs("
                "run_id,session_id,project_id,state,started_at,updated_at) "
                "VALUES(?,?,?,?,?,?)",
                (run_id, session_id, project_id, ExecutionState.RECEIVED.value, now, now),
            )
            self._event(db, run_id, None, ExecutionState.RECEIVED, "run_started", {})
        return run_id

    def transition(
        self,
        run_id: str,
        next_state: ExecutionState,
        event: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as db:
            row = db.execute("SELECT state FROM workflow_runs WHERE run_id=?", (run_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown workflow run: {run_id}")
            current = ExecutionState(row["state"])
            if next_state not in _ALLOWED_TRANSITIONS[current]:
                raise ValueError(
                    f"Invalid workflow transition: {current.value} -> {next_state.value}"
                )
            db.execute(
                "UPDATE workflow_runs SET state=?,updated_at=?,metadata_json=? WHERE run_id=?",
                (
                    next_state.value,
                    utc_now(),
                    json.dumps(metadata or {}, ensure_ascii=False),
                    run_id,
                ),
            )
            self._event(db, run_id, current, next_state, event, metadata or {})

    def fail_run(self, run_id: str, error: Exception) -> None:
        with self._connect() as db:
            row = db.execute("SELECT state FROM workflow_runs WHERE run_id=?", (run_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown workflow run: {run_id}")
            current = ExecutionState(row["state"])
            if current in {ExecutionState.COMPLETED, ExecutionState.FAILED}:
                return
            db.execute(
                "UPDATE workflow_runs SET state=?,updated_at=?,"
                "error_type=?,error_message=? WHERE run_id=?",
                (
                    ExecutionState.FAILED.value,
                    utc_now(),
                    type(error).__name__,
                    str(error)[:1000],
                    run_id,
                ),
            )
            self._event(
                db,
                run_id,
                current,
                ExecutionState.FAILED,
                "run_failed",
                {"error_type": type(error).__name__},
            )

    def _event(
        self,
        db: sqlite3.Connection,
        run_id: str,
        from_state: ExecutionState | None,
        to_state: ExecutionState,
        event: str,
        metadata: dict[str, Any],
    ) -> None:
        db.execute(
            "INSERT INTO workflow_events("
            "event_id,run_id,from_state,to_state,event,created_at,metadata_json) "
            "VALUES(?,?,?,?,?,?,?)",
            (
                str(uuid.uuid4()),
                run_id,
                from_state.value if from_state else None,
                to_state.value,
                event,
                utc_now(),
                json.dumps(metadata, ensure_ascii=False),
            ),
        )

    def get_run(self, run_id: str) -> dict[str, Any]:
        with self._connect() as db:
            run = db.execute("SELECT * FROM workflow_runs WHERE run_id=?", (run_id,)).fetchone()
            if run is None:
                raise KeyError(f"Unknown workflow run: {run_id}")
            events = db.execute(
                "SELECT * FROM workflow_events WHERE run_id=? ORDER BY created_at", (run_id,)
            ).fetchall()
        return dict(run) | {
            "metadata": json.loads(run["metadata_json"]),
            "events": [
                dict(event) | {"metadata": json.loads(event["metadata_json"])} for event in events
            ],
        }

    def list_runs(self, session_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if not 1 <= limit <= 200:
            raise ValueError("limit must be between 1 and 200")
        with self._connect() as db:
            if session_id:
                rows = db.execute(
                    "SELECT * FROM workflow_runs WHERE session_id=? "
                    "ORDER BY started_at DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM workflow_runs ORDER BY started_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [dict(row) | {"metadata": json.loads(row["metadata_json"])} for row in rows]
