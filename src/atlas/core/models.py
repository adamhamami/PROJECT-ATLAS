"""Shared typed domain models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class ExecutionState(StrEnum):
    RECEIVED = "received"
    UNDERSTANDING = "understanding"
    RETRIEVING = "retrieving"
    PLANNING = "planning"
    WAITING_APPROVAL = "waiting_approval"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: str
    content: str
    created_at: str = field(default_factory=utc_now)
    tool_calls: tuple[dict[str, Any], ...] = ()
    tool_name: str | None = None

    def __post_init__(self) -> None:
        if self.role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"Unsupported message role: {self.role}")
        if not isinstance(self.content, str):
            raise TypeError("Message content must be a string")


@dataclass(frozen=True, slots=True)
class RetrievedDocument:
    chunk_id: str
    content: str
    source: str
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LLMResult:
    content: str
    model: str
    done_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_duration_ns: int | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ChatResponse:
    session_id: str
    run_id: str
    answer: str
    state: ExecutionState
    model: str
    sources: tuple[RetrievedDocument, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)
