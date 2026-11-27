import subprocess
from pathlib import Path

import pytest

from atlas.tools.docker_sandbox import DockerPythonSandbox


def test_docker_sandbox_runs_script_with_restrictive_flags(tmp_path: Path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    script = workspace / "check.py"
    script.write_text("print('ok')", encoding="utf-8")
    monkeypatch.setattr("atlas.tools.docker_sandbox.shutil.which", lambda _name: "/usr/bin/docker")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[1] == "image":
            return subprocess.CompletedProcess(command, 0, "image present", "")
        return subprocess.CompletedProcess(command, 0, "ok", "")

    monkeypatch.setattr("atlas.tools.docker_sandbox.subprocess.run", fake_run)
    result = DockerPythonSandbox().run_python(script, workspace, 10)
    assert result["returncode"] == 0
    assert result["stdout"] == "ok"
    run_command = next(command for command in calls if command[1] == "run")
    assert "--network" in run_command and "none" in run_command
    assert "--read-only" in run_command
    assert "--cap-drop" in run_command and "ALL" in run_command
    assert "readonly" in " ".join(run_command)


def test_docker_sandbox_rejects_path_outside_workspace(tmp_path: Path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("print('x')", encoding="utf-8")
    monkeypatch.setattr("atlas.tools.docker_sandbox.shutil.which", lambda _name: "/usr/bin/docker")
    sandbox = DockerPythonSandbox()
    with pytest.raises(ValueError, match="inside the authorized workspace"):
        sandbox.run_python(outside, workspace, 5)


def test_docker_sandbox_reports_timeout_and_requests_cleanup(tmp_path: Path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    script = workspace / "slow.py"
    script.write_text("while True: pass", encoding="utf-8")
    monkeypatch.setattr("atlas.tools.docker_sandbox.shutil.which", lambda _name: "/usr/bin/docker")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[1] == "image":
            return subprocess.CompletedProcess(command, 0, "present", "")
        if command[1] == "run":
            raise subprocess.TimeoutExpired(command, timeout=1)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("atlas.tools.docker_sandbox.subprocess.run", fake_run)
    result = DockerPythonSandbox().run_python(script, workspace, 1)
    assert result["returncode"] == 124
    assert [call[1] for call in calls if call[1] in {"kill", "rm"}] == ["kill", "rm"]
