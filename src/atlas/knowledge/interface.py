"""Knowledge retrieval interface; the existing Hybrid RAG is adapted later."""

from __future__ import annotations

from typing import Protocol

from atlas.core.models import RetrievedDocument


class KnowledgeEngine(Protocol):
    def retrieve(
        self, query: str, project_id: str | None = None, top_k: int = 7
    ) -> list[RetrievedDocument]: ...


class EmptyKnowledgeEngine:
    """Explicit no-op adapter used until the protected RAG dependencies are installed."""

    def retrieve(
        self, query: str, project_id: str | None = None, top_k: int = 7
    ) -> list[RetrievedDocument]:
        return []
