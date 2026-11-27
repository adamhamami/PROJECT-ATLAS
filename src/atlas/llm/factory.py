"""Single source of truth for the configured chat backend."""

from __future__ import annotations

from atlas.config import Settings
from atlas.llm.interface import LLMClient
from atlas.llm.ollama_client import OllamaClient
from atlas.llm.remote_client import RemoteLLMClient


def create_llm(settings: Settings) -> LLMClient:
    """Build the chat client. Embeddings always remain local Ollama."""
    if settings.llm_provider == "ollama":
        return OllamaClient(
            settings.ollama_base_url,
            settings.llm_timeout_seconds,
            settings.embedding_timeout_seconds,
        )
    if settings.llm_provider == "remote":
        if not settings.remote_llm_base_url or not settings.remote_llm_model:
            raise ValueError("Remote LLM base URL and model are required")
        if not settings.remote_llm_api_token:
            raise ValueError("Remote LLM token is required")
        return RemoteLLMClient(
            settings.remote_llm_base_url,
            settings.remote_llm_api_token,
            settings.remote_llm_model,
            allow_remote_inference=settings.allow_remote_inference,
            timeout_seconds=settings.remote_llm_timeout_seconds,
        )
    raise ValueError(f"Unsupported ATLAS_LLM_PROVIDER: {settings.llm_provider}")
