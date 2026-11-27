"""Permission-aware tool registry with workspace path confinement."""

from __future__ import annotations

import ast
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from atlas.research.engine import ResearchEngine

logger = logging.getLogger(__name__)


class ToolRisk(StrEnum):
    READ = "read"
    REVERSIBLE = "reversible"
    SENSITIVE = "sensitive"


@dataclass(frozen=True, slots=True)
class ToolContext:
    workspace: Path
    approved: bool = False
    origin: str = "user"


@dataclass(frozen=True, slots=True)
class ToolResult:
    status: str
    output: Any = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    risk: ToolRisk
    handler: Callable[[dict[str, Any], ToolContext], Any]
    validator: Callable[[dict[str, Any]], None]
    parameters: dict[str, Any]


class PythonSandbox(Protocol):
    """Platform-specific isolated execution backend; must enforce OS/container isolation."""

    def run_python(self, path: Path, workspace: Path, timeout_seconds: int) -> dict[str, Any]: ...


class ToolRegistry:
    def __init__(self, require_approval: bool = True) -> None:
        self.require_approval = require_approval
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name}")
        self._tools[spec.name] = spec

    def describe(self) -> list[dict[str, str]]:
        return [
            {"name": spec.name, "description": spec.description, "risk": spec.risk.value}
            for spec in self._tools.values()
        ]

    def ollama_tools(self, allowed_risks: set[ToolRisk] | None = None) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        for spec in self._tools.values():
            if allowed_risks is not None and spec.risk not in allowed_risks:
                continue
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": spec.parameters,
                    },
                }
            )
        return tools

    def execute(self, name: str, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult("error", error=f"Unknown tool: {name}")
        if not isinstance(arguments, dict):
            return ToolResult("error", error="Tool arguments must be a JSON object")
        try:
            spec.validator(arguments)
        except (TypeError, ValueError, KeyError) as exc:
            return ToolResult("error", error=f"Invalid arguments: {exc}")
        approval_needed = spec.risk == ToolRisk.SENSITIVE or (
            context.origin == "agent" and spec.risk != ToolRisk.READ
        )
        if self.require_approval and approval_needed and not context.approved:
            logger.warning(
                "tool_approval_required",
                extra={
                    "event": "tool_approval_required",
                    "tool_name": name,
                    "status": "approval_required",
                },
            )
            return ToolResult("approval_required", error=f"Explicit approval required for {name}")
        started = time.perf_counter()
        try:
            output = spec.handler(arguments, context)
            logger.info(
                "tool_executed",
                extra={
                    "event": "tool_executed",
                    "tool_name": name,
                    "status": "success",
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                },
            )
            return ToolResult("success", output=output)
        except Exception as exc:  # tool boundary: convert errors into structured results
            logger.exception(
                "tool_failed",
                extra={
                    "event": "tool_failed",
                    "tool_name": name,
                    "status": "error",
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                },
            )
            return ToolResult("error", error=f"{type(exc).__name__}: {exc}")


def _require_keys(required: set[str], allowed: set[str]) -> Callable[[dict[str, Any]], None]:
    def validate(arguments: dict[str, Any]) -> None:
        missing = required - arguments.keys()
        extra = arguments.keys() - allowed
        if missing:
            raise ValueError(f"missing keys: {sorted(missing)}")
        if extra:
            raise ValueError(f"unexpected keys: {sorted(extra)}")

    return validate


def confined_path(workspace: Path, relative_path: str) -> Path:
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError("path must be a non-empty string")
    root = workspace.resolve()
    target = (root / relative_path).resolve()
    if target != root and root not in target.parents:
        raise ValueError("path escapes the authorized workspace")
    return target


def build_default_registry(
    require_approval: bool = True,
    sandbox_runner: PythonSandbox | None = None,
    research_engine: ResearchEngine | None = None,
) -> ToolRegistry:
    registry = ToolRegistry(require_approval=require_approval)

    def read_file(args: dict[str, Any], ctx: ToolContext) -> str:
        path = confined_path(ctx.workspace, args["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        upper_limit = 50_000 if ctx.origin == "agent" else 1_000_000
        max_bytes = int(args.get("max_bytes", min(200_000, upper_limit)))
        if not 1 <= max_bytes <= upper_limit:
            raise ValueError(f"max_bytes must be between 1 and {upper_limit}")
        with path.open("rb") as stream:
            content = stream.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise ValueError("file exceeds the configured read limit")
        return content.decode("utf-8", errors="replace")

    def list_files(args: dict[str, Any], ctx: ToolContext) -> list[str]:
        subdirectory = confined_path(ctx.workspace, args.get("subdirectory", "."))
        if not subdirectory.is_dir():
            raise NotADirectoryError(subdirectory)
        limit = int(args.get("max_results", 100))
        if not 1 <= limit <= 500:
            raise ValueError("max_results must be between 1 and 500")
        ignored = {
            ".git",
            ".venv",
            "__pycache__",
            "node_modules",
            "data",
            "vendor",
            ".pytest_cache",
        }
        found: list[str] = []
        root = ctx.workspace.resolve()
        for current, directories, files in os.walk(subdirectory, followlinks=False):
            directories[:] = sorted(name for name in directories if name not in ignored)
            for filename in sorted(files):
                candidate = Path(current) / filename
                if candidate.is_symlink():
                    continue
                resolved = candidate.resolve()
                if root not in resolved.parents:
                    continue
                found.append(resolved.relative_to(root).as_posix())
                if len(found) >= limit:
                    return found
        return found

    def inspect_python(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        path = confined_path(ctx.workspace, args["path"])
        if not path.is_file() or path.suffix.lower() != ".py":
            raise ValueError("path must point to an existing .py file")
        if path.stat().st_size > 200_000:
            raise ValueError("Python file exceeds the 200 KB inspection limit")
        source = path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            return {
                "syntax_valid": False,
                "syntax_error": {"line": exc.lineno, "offset": exc.offset, "message": exc.msg},
                "line_count": len(source.splitlines()),
            }
        imports: list[str] = []
        functions: list[str] = []
        classes: list[str] = []
        branches = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.append(node.name)
            elif isinstance(node, ast.ClassDef):
                classes.append(node.name)
            elif isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.Match)):
                branches += 1
        return {
            "syntax_valid": True,
            "line_count": len(source.splitlines()),
            "imports": sorted(set(imports)),
            "functions": functions,
            "classes": classes,
            "branch_nodes": branches,
        }

    def create_file(args: dict[str, Any], ctx: ToolContext) -> str:
        path = confined_path(ctx.workspace, args["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError("refusing to overwrite an existing file")
        content = args["content"]
        if len(content.encode("utf-8")) > 1_000_000:
            raise ValueError("file exceeds the 1 MB write limit")
        # Exclusive creation closes the exists()-then-write race: a file that
        # appears between the check and the write must never be overwritten.
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(content)
        except FileExistsError as exc:
            raise FileExistsError("refusing to overwrite an existing file") from exc
        return str(path.relative_to(ctx.workspace.resolve()))

    registry.register(
        ToolSpec(
            "list_workspace_files",
            "List files under a workspace directory without following symlinks.",
            ToolRisk.READ,
            list_files,
            _require_keys(set(), {"subdirectory", "max_results"}),
            {
                "type": "object",
                "properties": {
                    "subdirectory": {
                        "type": "string",
                        "description": "Relative directory inside workspace; defaults to root",
                    },
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 500},
                },
                "additionalProperties": False,
            },
        )
    )
    registry.register(
        ToolSpec(
            "inspect_python_file",
            "Parse a Python file and summarize imports, functions, "
            "classes and syntax errors without executing it.",
            ToolRisk.READ,
            inspect_python,
            _require_keys({"path"}, {"path"}),
            {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative .py file path inside workspace",
                    }
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        )
    )
    registry.register(
        ToolSpec(
            "read_workspace_file",
            "Read a UTF-8 file inside the authorized workspace.",
            ToolRisk.READ,
            read_file,
            _require_keys({"path"}, {"path", "max_bytes"}),
            {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path inside the authorized workspace",
                    },
                    "max_bytes": {"type": "integer", "minimum": 1, "maximum": 50000},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        )
    )
    registry.register(
        ToolSpec(
            "create_workspace_file",
            "Create a new file without overwriting existing files.",
            ToolRisk.REVERSIBLE,
            create_file,
            _require_keys({"path", "content"}, {"path", "content"}),
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string", "maxLength": 1000000},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        )
    )
    if research_engine is not None:

        def web_search(args: dict[str, Any], _ctx: ToolContext) -> dict[str, Any]:
            return research_engine.search(args["query"], int(args.get("max_results", 5)))

        registry.register(
            ToolSpec(
                "web_search",
                "Search the public web and return short source snippets with URLs.",
                ToolRisk.READ,
                web_search,
                _require_keys({"query"}, {"query", "max_results"}),
                {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "minLength": 1, "maxLength": 500},
                        "max_results": {"type": "integer", "minimum": 1, "maximum": 5},
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            )
        )

    if sandbox_runner is not None:

        def run_python(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
            path = confined_path(ctx.workspace, args["path"])
            if not path.is_file() or path.suffix != ".py":
                raise ValueError("only an existing .py file in the workspace can be executed")
            timeout = int(args.get("timeout_seconds", 30))
            if not 1 <= timeout <= 120:
                raise ValueError("timeout_seconds must be between 1 and 120")
            return sandbox_runner.run_python(path, ctx.workspace.resolve(), timeout)

        registry.register(
            ToolSpec(
                "run_python_file",
                "Execute an existing Python file in an OS-isolated sandbox (sensitive).",
                ToolRisk.SENSITIVE,
                run_python,
                _require_keys({"path"}, {"path", "timeout_seconds"}),
                {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 120},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            )
        )
    return registry
