"""Typed boundary for chat backends used by AtlasEngine."""

from __future__ import annotations

from typing import Any, Protocol

from atlas.core.models import ChatMessage, LLMResult


class LLMClient(Protocol):
    """Minimal contract implemented by local Ollama and optional remote backends."""

    def chat(
        self,
        messages: list[ChatMessage],
        model: str,
        *,
        temperature: float,
        num_predict: int,
        num_ctx: int,
        tools: list[dict[str, Any]] | None = None,
        think: bool = False,
    ) -> LLMResult: ...

    def health(self) -> dict[str, Any]: ...
