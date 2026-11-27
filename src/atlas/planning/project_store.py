"""SQLite project and task-plan persistence; never performs project file actions."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from atlas.core.models import utc_now
from atlas.planning.planner import TaskPlan, TaskStatus


class ProjectStore:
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
                CREATE TABLE IF NOT EXISTS projects (
                    project_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    description TEXT NOT NULL DEFAULT '',
                    root_path TEXT,
                    is_archived INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS task_plans (
                    plan_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(project_id),
                    objective TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS planned_tasks (
                    task_id TEXT PRIMARY KEY,
                    plan_id TEXT NOT NULL REFERENCES task_plans(plan_id) ON DELETE CASCADE,
                    project_id TEXT NOT NULL REFERENCES projects(project_id),
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    dependencies_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL CHECK(
                        status IN ('pending','running','blocked','completed','failed')
                    ),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_tasks_project_status
                    ON planned_tasks(project_id, status, created_at);
                """
            )

    def create_project(
        self, name: str, description: str = "", root_path: str | None = None
    ) -> dict[str, Any]:
        if not name.strip():
            raise ValueError("Project name is required")
        project_id = str(uuid.uuid4())
        now = utc_now()
        with self._connect() as db:
            db.execute(
                "INSERT INTO projects("
                "project_id,name,description,root_path,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?)",
                (project_id, name.strip(), description.strip(), root_path, now, now),
            )
        return self.get_project(project_id)

    def get_project(self, project_id: str) -> dict[str, Any]:
        with self._connect() as db:
            row = db.execute("SELECT * FROM projects WHERE project_id=?", (project_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown project: {project_id}")
        result = dict(row)
        result["is_archived"] = bool(result["is_archived"])
        return result

    def list_projects(self, include_archived: bool = False) -> list[dict[str, Any]]:
        query = "SELECT * FROM projects"
        if not include_archived:
            query += " WHERE is_archived=0"
        query += " ORDER BY updated_at DESC"
        with self._connect() as db:
            rows = db.execute(query).fetchall()
        return [dict(row) | {"is_archived": bool(row["is_archived"])} for row in rows]

    def update_project(
        self,
        project_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        root_path: str | None = None,
    ) -> dict[str, Any]:
        current = self.get_project(project_id)
        next_name = current["name"] if name is None else name.strip()
        next_description = current["description"] if description is None else description.strip()
        next_root = current["root_path"] if root_path is None else root_path
        if not next_name:
            raise ValueError("Project name cannot be empty")
        with self._connect() as db:
            db.execute(
                "UPDATE projects SET name=?,description=?,root_path=?,"
                "updated_at=? WHERE project_id=?",
                (next_name, next_description, next_root, utc_now(), project_id),
            )
        return self.get_project(project_id)

    def archive_project(self, project_id: str) -> None:
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE projects SET is_archived=1,updated_at=? WHERE project_id=?",
                (utc_now(), project_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"Unknown project: {project_id}")

    def create_plan(self, project_id: str, plan: TaskPlan) -> dict[str, Any]:
        plan.validate()
        project = self.get_project(project_id)
        if project["is_archived"]:
            raise ValueError("Cannot create a task plan for an archived project")
        now = utc_now()
        with self._connect() as db:
            db.execute(
                "INSERT INTO task_plans(plan_id,project_id,objective,created_at) VALUES(?,?,?,?)",
                (plan.plan_id, project_id, plan.objective, now),
            )
            for task in plan.tasks:
                db.execute(
                    "INSERT INTO planned_tasks("
                    "task_id,plan_id,project_id,title,description,"
                    "dependencies_json,status,created_at,updated_at) "
                    "VALUES(?,?,?,?,?,?,?,?,?)",
                    (
                        task.task_id,
                        plan.plan_id,
                        project_id,
                        task.title,
                        task.description,
                        json.dumps(task.dependencies),
                        task.status.value,
                        now,
                        now,
                    ),
                )
        return self.get_plan(plan.plan_id)

    def get_plan(self, plan_id: str) -> dict[str, Any]:
        with self._connect() as db:
            plan = db.execute("SELECT * FROM task_plans WHERE plan_id=?", (plan_id,)).fetchone()
            if plan is None:
                raise KeyError(f"Unknown plan: {plan_id}")
            tasks = db.execute(
                "SELECT * FROM planned_tasks WHERE plan_id=? ORDER BY created_at", (plan_id,)
            ).fetchall()
        return {
            "plan_id": plan["plan_id"],
            "project_id": plan["project_id"],
            "objective": plan["objective"],
            "created_at": plan["created_at"],
            "tasks": [
                dict(task)
                | {
                    "dependencies": json.loads(task["dependencies_json"]),
                    "status": task["status"],
                }
                for task in tasks
            ],
        }

    def list_tasks(self, project_id: str, status: str | None = None) -> list[dict[str, Any]]:
        self.get_project(project_id)
        with self._connect() as db:
            if status:
                rows = db.execute(
                    "SELECT * FROM planned_tasks WHERE project_id=? "
                    "AND status=? ORDER BY created_at",
                    (project_id, status),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM planned_tasks WHERE project_id=? ORDER BY created_at",
                    (project_id,),
                ).fetchall()
        return [dict(row) | {"dependencies": json.loads(row["dependencies_json"])} for row in rows]

    def update_task_status(self, task_id: str, status: TaskStatus) -> dict[str, Any]:
        with self._connect() as db:
            task = db.execute("SELECT * FROM planned_tasks WHERE task_id=?", (task_id,)).fetchone()
            if task is None:
                raise KeyError(f"Unknown task: {task_id}")
            project = db.execute(
                "SELECT is_archived FROM projects WHERE project_id=?", (task["project_id"],)
            ).fetchone()
            if project is None:
                raise RuntimeError("Task references a missing project")
            if project["is_archived"]:
                raise ValueError("Cannot update tasks in an archived project")
            current = TaskStatus(task["status"])
            allowed = {
                TaskStatus.PENDING: {TaskStatus.RUNNING, TaskStatus.BLOCKED},
                TaskStatus.RUNNING: {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.BLOCKED},
                TaskStatus.BLOCKED: {TaskStatus.PENDING, TaskStatus.RUNNING},
                TaskStatus.FAILED: {TaskStatus.PENDING},
                TaskStatus.COMPLETED: set(),
            }
            if status not in allowed[current]:
                raise ValueError(
                    f"Invalid task status transition: {current.value} -> {status.value}"
                )
            if status == TaskStatus.RUNNING:
                dependencies = json.loads(task["dependencies_json"])
                for dependency_id in dependencies:
                    dependency = db.execute(
                        "SELECT status FROM planned_tasks WHERE task_id=?", (dependency_id,)
                    ).fetchone()
                    if dependency is None or dependency["status"] != TaskStatus.COMPLETED.value:
                        raise ValueError("Task dependencies must be completed before starting")
            db.execute(
                "UPDATE planned_tasks SET status=?,updated_at=? WHERE task_id=?",
                (status.value, utc_now(), task_id),
            )
            updated = db.execute(
                "SELECT * FROM planned_tasks WHERE task_id=?", (task_id,)
            ).fetchone()
        return dict(updated) | {"dependencies": json.loads(updated["dependencies_json"])}
