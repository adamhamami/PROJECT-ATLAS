import pytest

from atlas.planning.planner import PlannedTask, TaskPlan, TaskStatus


def test_plan_returns_only_tasks_with_completed_dependencies() -> None:
    first = PlannedTask("Audit")
    second = PlannedTask("Implement", dependencies=[first.task_id])
    plan = TaskPlan("Build", [first, second])
    assert [task.title for task in plan.ready_tasks()] == ["Audit"]
    first.status = TaskStatus.COMPLETED
    assert [task.title for task in plan.ready_tasks()] == ["Implement"]


def test_plan_rejects_dependency_cycles() -> None:
    a = PlannedTask("A")
    b = PlannedTask("B", dependencies=[a.task_id])
    a.dependencies.append(b.task_id)
    with pytest.raises(ValueError, match="cycle"):
        TaskPlan("Cycle", [a, b]).validate()
