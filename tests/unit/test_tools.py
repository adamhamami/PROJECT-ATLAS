import os
import subprocess
from pathlib import Path

import pytest

from atlas.tools.registry import ToolContext, build_default_registry, confined_path


class FakeSandbox:
    def run_python(self, path: Path, workspace: Path, timeout_seconds: int):
        assert path.is_relative_to(workspace)
        return {"returncode": 0, "stdout": "isolated", "stderr": ""}


def test_path_confinement_rejects_parent_escape(tmp_path: Path) -> None:
    try:
        confined_path(tmp_path, "../outside.txt")
    except ValueError as error:
        assert "escapes" in str(error)
    else:
        raise AssertionError("path traversal was not rejected")


def test_read_and_create_file_are_workspace_scoped(tmp_path: Path) -> None:
    registry = build_default_registry()
    context = ToolContext(tmp_path)
    created = registry.execute(
        "create_workspace_file", {"path": "notes/a.txt", "content": "hello"}, context
    )
    assert created.status == "success"
    read = registry.execute("read_workspace_file", {"path": "notes/a.txt"}, context)
    assert read.status == "success"
    assert read.output == "hello"
    overwrite = registry.execute(
        "create_workspace_file", {"path": "notes/a.txt", "content": "again"}, context
    )
    assert overwrite.status == "error"


def test_code_execution_is_not_registered_without_a_real_sandbox(tmp_path: Path) -> None:
    result = build_default_registry().execute(
        "run_python_file", {"path": "script.py"}, ToolContext(tmp_path)
    )
    assert result.status == "error"
    assert "Unknown tool" in result.error


def test_sensitive_code_execution_requires_approval_and_sandbox(tmp_path: Path) -> None:
    script = tmp_path / "script.py"
    script.write_text("print('hello')", encoding="utf-8")
    registry = build_default_registry(sandbox_runner=FakeSandbox())
    denied = registry.execute("run_python_file", {"path": "script.py"}, ToolContext(tmp_path))
    assert denied.status == "approval_required"
    allowed = registry.execute(
        "run_python_file", {"path": "script.py"}, ToolContext(tmp_path, approved=True)
    )
    assert allowed.status == "success"
    assert allowed.output["stdout"] == "isolated"


def test_unknown_tool_is_rejected(tmp_path: Path) -> None:
    result = build_default_registry().execute("delete_everything", {}, ToolContext(tmp_path))
    assert result.status == "error"


def test_list_workspace_files_skips_private_and_vendor_directories(tmp_path: Path) -> None:
    registry = build_default_registry()
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('ok')", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "secret.py").write_text("secret", encoding="utf-8")
    result = registry.execute("list_workspace_files", {}, ToolContext(tmp_path, origin="agent"))
    assert result.status == "success"
    assert result.output == ["src/main.py"]


def test_inspect_python_file_uses_ast_without_executing_code(tmp_path: Path) -> None:
    registry = build_default_registry()
    path = tmp_path / "analysis.py"
    path.write_text(
        "import json\n\nclass Agent:\n    def run(self):\n        if True:\n            return json.dumps({})\n",  # noqa: E501
        encoding="utf-8",
    )
    result = registry.execute(
        "inspect_python_file", {"path": "analysis.py"}, ToolContext(tmp_path, origin="agent")
    )
    assert result.status == "success"
    assert result.output["syntax_valid"] is True
    assert result.output["imports"] == ["json"]
    assert result.output["classes"] == ["Agent"]
    assert result.output["functions"] == ["run"]


def test_inspect_python_file_reports_syntax_error_without_execution(tmp_path: Path) -> None:
    registry = build_default_registry()
    (tmp_path / "broken.py").write_text("def broken(:\n pass\n", encoding="utf-8")
    result = registry.execute(
        "inspect_python_file", {"path": "broken.py"}, ToolContext(tmp_path, origin="agent")
    )
    assert result.status == "success"
    assert result.output["syntax_valid"] is False
    assert result.output["syntax_error"]["line"] == 1


def test_confined_path_rejects_symlink_escape(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    link = workspace / "link.txt"
    try:
        link.symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"symlink creation not permitted: {exc}")
    try:
        confined_path(workspace, "link.txt")
    except ValueError as exc:
        assert "escapes" in str(exc)
    else:
        raise AssertionError("symlink escape was not rejected")


def test_confined_path_rejects_windows_junction_escape(tmp_path: Path) -> None:
    if os.name != "nt":
        pytest.skip("Windows junction test")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    junction = workspace / "junction"
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(junction), str(outside)],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        pytest.skip(f"junction creation not permitted: {result.stderr.strip()}")
    try:
        confined_path(workspace, "junction/secret.txt")
    except ValueError as exc:
        assert "escapes" in str(exc)
    else:
        raise AssertionError("junction escape was not rejected")


def test_create_file_exclusive_create_wins_path_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = build_default_registry()
    path = tmp_path / "race.txt"
    path.write_text("preexisting", encoding="utf-8")
    monkeypatch.setattr(Path, "exists", lambda self: False)
    result = registry.execute(
        "create_workspace_file",
        {"path": "race.txt", "content": "replacement"},
        ToolContext(tmp_path),
    )
    assert result.status == "error"
    assert "refusing to overwrite" in (result.error or "")
    assert path.read_text(encoding="utf-8") == "preexisting"
