"""Optional DDGS provider. Import is lazy so the core runtime has no search dependency."""

from __future__ import annotations

from typing import Any

from atlas.research.engine import ResearchError


class DDGSProvider:
    def __init__(self, region: str = "fr-fr", safesearch: str = "moderate") -> None:
        self.region = region
        self.safesearch = safesearch

    def search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        try:
            from ddgs import DDGS
        except ImportError as exc:
            raise ResearchError(
                "Install PROJECT ATLAS with the [research] extra to enable web search"
            ) from exc
        try:
            return DDGS().text(
                query,
                region=self.region,
                safesearch=self.safesearch,
                max_results=max_results,
                backend="auto",
            )
        except Exception as exc:
            raise ResearchError(f"DDGS provider error: {type(exc).__name__}: {exc}") from exc
