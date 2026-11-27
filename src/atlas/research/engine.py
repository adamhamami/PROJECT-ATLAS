"""Provider-agnostic web research interface with source normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlparse


class ResearchError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    domain: str


class SearchProvider(Protocol):
    def search(self, query: str, max_results: int) -> list[dict[str, Any]]: ...


class ResearchEngine:
    def __init__(self, provider: SearchProvider) -> None:
        self.provider = provider

    def search(self, query: str, max_results: int = 5) -> dict[str, Any]:
        query = query.strip()
        if not query or len(query) > 500:
            raise ValueError("query must contain 1 to 500 characters")
        if not 1 <= max_results <= 5:
            raise ValueError("max_results must be between 1 and 5")
        try:
            raw_results = self.provider.search(query, max_results)
        except Exception as exc:
            raise ResearchError(f"Web search failed: {type(exc).__name__}: {exc}") from exc
        normalized: list[SearchResult] = []
        seen: set[str] = set()
        for item in raw_results:
            url = str(item.get("href") or item.get("url") or "").strip()
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc or url in seen:
                continue
            seen.add(url)
            normalized.append(
                SearchResult(
                    title=str(item.get("title") or "Untitled")[:300],
                    url=url,
                    snippet=str(item.get("body") or item.get("snippet") or "")[:2500],
                    domain=parsed.netloc.lower(),
                )
            )
            if len(normalized) >= max_results:
                break
        return {
            "query": query,
            "results": [
                {
                    "title": item.title,
                    "url": item.url,
                    "snippet": item.snippet,
                    "domain": item.domain,
                }
                for item in normalized
            ],
        }
