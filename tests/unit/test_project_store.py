from pathlib import Path

import pytest

from atlas.planning.planner import PlannedTask, TaskPlan, TaskStatus
from atlas.planning.project_store import ProjectStore


def test_project_crud_and_archive(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "atlas.sqlite3")
    project = store.create_project("ATLAS", "Personal AI")
    assert project["name"] == "ATLAS"
    updated = store.update_project(project["project_id"], description="Updated")
    assert updated["description"] == "Updated"
    store.archive_project(project["project_id"])
    assert store.list_projects() == []
    assert store.list_projects(include_archived=True)[0]["is_archived"] is True


def test_task_plan_dependencies_and_state_transitions(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "atlas.sqlite3")
    project = store.create_project("ATLAS")
    first = PlannedTask("Audit")
    second = PlannedTask("Implement", dependencies=[first.task_id])
    plan = store.create_plan(project["project_id"], TaskPlan("Build Atlas", [first, second]))
    assert len(plan["tasks"]) == 2
    with pytest.raises(ValueError, match="dependencies must be completed"):
        store.update_task_status(second.task_id, TaskStatus.RUNNING)
    store.update_task_status(first.task_id, TaskStatus.RUNNING)
    store.update_task_status(first.task_id, TaskStatus.COMPLETED)
    store.update_task_status(second.task_id, TaskStatus.RUNNING)
    store.update_task_status(second.task_id, TaskStatus.COMPLETED)
    with pytest.raises(ValueError, match="Invalid task status transition"):
        store.update_task_status(second.task_id, TaskStatus.PENDING)


def test_archived_project_cannot_receive_new_plans(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "atlas.sqlite3")
    project = store.create_project("Archived")
    store.archive_project(project["project_id"])
    with pytest.raises(ValueError, match="archived project"):
        store.create_plan(project["project_id"], TaskPlan("No new tasks", [PlannedTask("Task")]))


def test_archived_project_tasks_cannot_be_reactivated_or_updated(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "atlas.sqlite3")
    project = store.create_project("Archived with tasks")
    task = PlannedTask("Existing task")
    store.create_plan(project["project_id"], TaskPlan("Existing plan", [task]))
    store.archive_project(project["project_id"])
    with pytest.raises(ValueError, match="archived project"):
        store.update_task_status(task.task_id, TaskStatus.RUNNING)


def test_plan_rejects_cycles_before_persistence(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "atlas.sqlite3")
    project = store.create_project("ATLAS")
    first = PlannedTask("A")
    second = PlannedTask("B", dependencies=[first.task_id])
    first.dependencies.append(second.task_id)
    with pytest.raises(ValueError, match="cycle"):
        store.create_plan(project["project_id"], TaskPlan("Cycle", [first, second]))
