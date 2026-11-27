"""Deterministic task-plan primitives; LLM-assisted decomposition is layered later."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import StrEnum


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(slots=True)
class PlannedTask:
    title: str
    description: str = ""
    dependencies: list[str] = field(default_factory=list)
    task_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: TaskStatus = TaskStatus.PENDING


@dataclass(slots=True)
class TaskPlan:
    objective: str
    tasks: list[PlannedTask]
    plan_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def validate(self) -> None:
        ids = {task.task_id for task in self.tasks}
        if len(ids) != len(self.tasks):
            raise ValueError("Task IDs must be unique")
        for task in self.tasks:
            unknown = set(task.dependencies) - ids
            if unknown:
                raise ValueError(f"Task {task.task_id} has unknown dependencies: {sorted(unknown)}")
            if task.task_id in task.dependencies:
                raise ValueError("A task cannot depend on itself")
        self._assert_acyclic()

    def _assert_acyclic(self) -> None:
        by_id = {task.task_id: task for task in self.tasks}
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(task_id: str) -> None:
            if task_id in visiting:
                raise ValueError("Task plan contains a dependency cycle")
            if task_id in visited:
                return
            visiting.add(task_id)
            for dependency in by_id[task_id].dependencies:
                visit(dependency)
            visiting.remove(task_id)
            visited.add(task_id)

        for task in by_id:
            visit(task)

    def ready_tasks(self) -> list[PlannedTask]:
        self.validate()
        completed = {task.task_id for task in self.tasks if task.status == TaskStatus.COMPLETED}
        return [
            task
            for task in self.tasks
            if task.status == TaskStatus.PENDING and set(task.dependencies).issubset(completed)
        ]
