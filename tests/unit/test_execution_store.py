from pathlib import Path

import pytest

from atlas.core.execution_store import ExecutionStore
from atlas.core.models import ExecutionState


def test_execution_store_records_valid_state_transitions(tmp_path: Path) -> None:
    store = ExecutionStore(tmp_path / "atlas.sqlite3")
    run_id = store.start_run("session-1", "project-1")
    store.transition(run_id, ExecutionState.UNDERSTANDING, "request_validated")
    store.transition(run_id, ExecutionState.RETRIEVING, "retrieval_started")
    store.transition(run_id, ExecutionState.EXECUTING, "generation_started")
    store.transition(run_id, ExecutionState.VERIFYING, "verification_started")
    store.transition(run_id, ExecutionState.COMPLETED, "done")
    run = store.get_run(run_id)
    assert run["state"] == "completed"
    assert [event["to_state"] for event in run["events"]] == [
        "received",
        "understanding",
        "retrieving",
        "executing",
        "verifying",
        "completed",
    ]


def test_execution_store_rejects_invalid_transition(tmp_path: Path) -> None:
    store = ExecutionStore(tmp_path / "atlas.sqlite3")
    run_id = store.start_run("session-1")
    with pytest.raises(ValueError, match="Invalid workflow transition"):
        store.transition(run_id, ExecutionState.COMPLETED, "skip_everything")


def test_execution_store_marks_failed_run(tmp_path: Path) -> None:
    store = ExecutionStore(tmp_path / "atlas.sqlite3")
    run_id = store.start_run("session-1")
    store.fail_run(run_id, RuntimeError("mock failure"))
    run = store.get_run(run_id)
    assert run["state"] == "failed"
    assert run["error_type"] == "RuntimeError"
    assert run["events"][-1]["event"] == "run_failed"
