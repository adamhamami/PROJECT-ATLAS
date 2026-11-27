"""Docker-backed, network-isolated, read-only Python execution sandbox."""

from __future__ import annotations

import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any


class DockerPythonSandbox:
    def __init__(
        self, image: str = "python:3.11-slim", memory_limit: str = "512m", cpu_limit: str = "1.0"
    ) -> None:
        self.image = image
        self.memory_limit = memory_limit
        self.cpu_limit = cpu_limit

    def available(self) -> bool:
        docker = shutil.which("docker")
        if not docker:
            return False
        try:
            result = subprocess.run(
                [docker, "image", "inspect", self.image],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def run_python(self, path: Path, workspace: Path, timeout_seconds: int) -> dict[str, Any]:
        docker = shutil.which("docker")
        if not docker:
            raise RuntimeError("Docker CLI is unavailable; code execution remains disabled")
        root = workspace.resolve()
        script = path.resolve()
        try:
            relative = script.relative_to(root).as_posix()
        except ValueError as exc:
            raise ValueError("Python script must be inside the authorized workspace") from exc
        if not script.is_file() or script.suffix.lower() != ".py":
            raise ValueError("Only an existing Python file can be executed")
        if not self.available():
            raise RuntimeError(f"Docker image {self.image} is not available locally")
        container_name = f"atlas-sandbox-{uuid.uuid4().hex[:12]}"
        command = [
            docker,
            "run",
            "--rm",
            "--name",
            container_name,
            "--network",
            "none",
            "--memory",
            self.memory_limit,
            "--memory-swap",
            self.memory_limit,
            "--cpus",
            self.cpu_limit,
            "--pids-limit",
            "64",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--user",
            "65534:65534",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=64m",
            "--mount",
            f"type=bind,source={root},target=/workspace,readonly",
            "--workdir",
            "/workspace",
            self.image,
            "python",
            "-B",
            relative,
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=timeout_seconds, check=False
            )
            return {
                "returncode": result.returncode,
                "stdout": result.stdout[-20_000:],
                "stderr": result.stderr[-20_000:],
                "sandbox": "docker-network-none-readonly",
            }
        except subprocess.TimeoutExpired as exc:
            for action in ("kill", "rm"):
                cleanup = [docker, action, "-f" if action == "rm" else container_name]
                if action == "rm":
                    cleanup.append(container_name)
                try:
                    subprocess.run(cleanup, capture_output=True, text=True, timeout=5, check=False)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            return {
                "returncode": 124,
                "stdout": (exc.stdout or "")[-20_000:] if isinstance(exc.stdout, str) else "",
                "stderr": "Execution timed out; sandbox termination was requested.",
                "sandbox": "docker-network-none-readonly",
            }
