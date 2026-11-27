"""Validated environment-based configuration for PROJECT ATLAS."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


@dataclass(frozen=True, slots=True)
class Settings:
    environment: str = "development"
    api_token: str | None = None
    log_level: str = "INFO"
    api_host: str = "127.0.0.1"
    api_port: int = 8765
    ollama_base_url: str = "http://127.0.0.1:11434"
    llm_provider: str = "ollama"
    llm_model: str = "qwen3-rag:8b"
    remote_llm_base_url: str | None = None
    remote_llm_api_token: str | None = None
    remote_llm_model: str | None = None
    allow_remote_inference: bool = False
    remote_llm_timeout_seconds: float = 120.0
    embedding_model: str = "nomic-embed-text:latest"
    data_dir: Path = Path("data")
    log_dir: Path = Path("logs")
    workspace_dir: Path = Path("workspace")
    max_concurrent_gpu_jobs: int = 1
    require_tool_approval: bool = True
    llm_timeout_seconds: float = 180.0
    embedding_timeout_seconds: float = 60.0
    max_context_chars: int = 10_500
    max_history_messages: int = 8
    num_ctx: int = 8192
    num_predict: int = 1024
    temperature: float = 0.2
    rag_enabled: bool = True
    research_enabled: bool = False
    code_execution_enabled: bool = False
    sandbox_image: str = "python:3.11-slim"
    rag_source_dir: Path = Path("vendor/hybrid_rag_source_normalized")
    rag_index_dir: Path = Path("vendor/hybrid_rag_source_normalized/data/indexes")
    rag_faiss_candidates: int = 60
    rag_bm25_candidates: int = 60
    rag_rrf_k: int = 20
    rag_faiss_weight: float = 1.0
    rag_bm25_weight: float = 2.0
    rag_glossary: bool = True
    rag_tokenizer_v2: bool = False
    # Legacy vendor ProjectKB remains disabled; this is a separate per-project index.
    rag_project_kb: bool = False
    project_scoped_kb_enabled: bool = False
    rag_reranker_model: str | None = "BAAI/bge-reranker-base"
    rag_reranker_device: str = "adaptive"
    rag_expected_chunks: int | None = 24_215
    rag_expected_dimension: int | None = 768

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> Settings:
        env = os.environ if environ is None else environ

        def integer(name: str, default: int) -> int:
            try:
                return int(env.get(name, default))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be an integer") from exc

        def floating(name: str, default: float) -> float:
            try:
                value = float(env.get(name, default))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be numeric") from exc
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            return value

        def boolean(name: str, default: bool) -> bool:
            raw = env.get(name)
            if raw is None:
                return default
            normalized = raw.strip().lower()
            if normalized in {"1", "true", "yes", "on"}:
                return True
            if normalized in {"0", "false", "no", "off"}:
                return False
            raise ValueError(f"{name} must be one of true/false, 1/0, yes/no, on/off")

        settings = cls(
            environment=env.get("ATLAS_ENV", "development"),
            api_token=(env.get("ATLAS_API_TOKEN") or "").strip() or None,
            log_level=env.get("ATLAS_LOG_LEVEL", "INFO").upper(),
            api_host=env.get("ATLAS_API_HOST", "127.0.0.1"),
            api_port=integer("ATLAS_API_PORT", 8765),
            ollama_base_url=env.get("ATLAS_OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
            llm_provider=env.get("ATLAS_LLM_PROVIDER", "ollama").strip().lower(),
            llm_model=env.get("ATLAS_LLM_MODEL", "qwen3-rag:8b"),
            remote_llm_base_url=(env.get("ATLAS_REMOTE_LLM_BASE_URL") or "").strip() or None,
            remote_llm_api_token=(env.get("ATLAS_REMOTE_LLM_TOKEN") or "").strip() or None,
            remote_llm_model=(env.get("ATLAS_REMOTE_LLM_MODEL") or "").strip() or None,
            allow_remote_inference=boolean("ATLAS_ALLOW_REMOTE_INFERENCE", False),
            remote_llm_timeout_seconds=floating("ATLAS_REMOTE_LLM_TIMEOUT_SECONDS", 120.0),
            embedding_model=env.get("ATLAS_EMBED_MODEL", "nomic-embed-text:latest"),
            data_dir=Path(env.get("ATLAS_DATA_DIR", "./data")),
            log_dir=Path(env.get("ATLAS_LOG_DIR", "./logs")),
            workspace_dir=Path(env.get("ATLAS_WORKSPACE_DIR", "./workspace")),
            max_concurrent_gpu_jobs=integer("ATLAS_MAX_CONCURRENT_GPU_JOBS", 1),
            require_tool_approval=boolean("ATLAS_REQUIRE_TOOL_APPROVAL", True),
            llm_timeout_seconds=floating("ATLAS_LLM_TIMEOUT_SECONDS", 180.0),
            embedding_timeout_seconds=floating("ATLAS_EMBED_TIMEOUT_SECONDS", 60.0),
            max_context_chars=integer("ATLAS_MAX_CONTEXT_CHARS", 10_500),
            max_history_messages=integer("ATLAS_MAX_HISTORY_MESSAGES", 8),
            num_ctx=integer("ATLAS_NUM_CTX", 8192),
            num_predict=integer("ATLAS_NUM_PREDICT", 1024),
            temperature=floating("ATLAS_TEMPERATURE", 0.2),
            rag_enabled=boolean("ATLAS_RAG_ENABLED", True),
            research_enabled=boolean("ATLAS_RESEARCH_ENABLED", False),
            code_execution_enabled=boolean("ATLAS_CODE_EXECUTION_ENABLED", False),
            sandbox_image=env.get("ATLAS_SANDBOX_IMAGE", "python:3.11-slim"),
            rag_source_dir=Path(
                env.get("ATLAS_RAG_SOURCE_DIR", "./vendor/hybrid_rag_source_normalized")
            ),
            rag_index_dir=Path(
                env.get("ATLAS_RAG_INDEX_DIR", "./vendor/hybrid_rag_source_normalized/data/indexes")
            ),
            rag_faiss_candidates=integer("ATLAS_RAG_FAISS_CANDIDATES", 60),
            rag_bm25_candidates=integer("ATLAS_RAG_BM25_CANDIDATES", 60),
            rag_rrf_k=integer("ATLAS_RAG_RRF_K", 20),
            rag_faiss_weight=floating("ATLAS_RAG_FAISS_WEIGHT", 1.0),
            rag_bm25_weight=floating("ATLAS_RAG_BM25_WEIGHT", 2.0),
            rag_glossary=boolean("ATLAS_RAG_GLOSSARY", True),
            rag_tokenizer_v2=boolean("ATLAS_RAG_TOKENIZER_V2", False),
            rag_project_kb=boolean("ATLAS_RAG_PROJECT_KB", False),
            project_scoped_kb_enabled=boolean("ATLAS_PROJECT_SCOPED_KB_ENABLED", False),
            rag_reranker_model=(
                None
                if (env.get("ATLAS_RAG_RERANKER_MODEL", "BAAI/bge-reranker-base") or "")
                .strip()
                .lower()
                in {"none", "off", "false"}
                else (env.get("ATLAS_RAG_RERANKER_MODEL", "BAAI/bge-reranker-base") or "").strip()
                or None
            ),
            rag_reranker_device=env.get("ATLAS_RAG_RERANKER_DEVICE", "adaptive").strip().lower(),
            rag_expected_chunks=(
                integer("ATLAS_RAG_EXPECTED_CHUNKS", 24_215)
                if env.get("ATLAS_RAG_EXPECTED_CHUNKS", "24215").strip().lower()
                not in {"", "none", "off"}
                else None
            ),
            rag_expected_dimension=(
                integer("ATLAS_RAG_EXPECTED_DIMENSION", 768)
                if env.get("ATLAS_RAG_EXPECTED_DIMENSION", "768").strip().lower()
                not in {"", "none", "off"}
                else None
            ),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if not 1 <= self.api_port <= 65535:
            raise ValueError("ATLAS_API_PORT must be between 1 and 65535")
        if self.max_concurrent_gpu_jobs != 1:
            raise ValueError(
                "Only one concurrent GPU job is supported by the initial resource policy"
            )
        if not self.require_tool_approval:
            raise ValueError("ATLAS_REQUIRE_TOOL_APPROVAL cannot be disabled in the secure MVP")
        if self.project_scoped_kb_enabled and not self.rag_enabled:
            raise ValueError("ATLAS_PROJECT_SCOPED_KB_ENABLED requires ATLAS_RAG_ENABLED")
        if self.rag_project_kb:
            raise ValueError(
                "ATLAS_RAG_PROJECT_KB is the legacy global ProjectKB and must remain disabled; "
                "use ATLAS_PROJECT_SCOPED_KB_ENABLED for isolated per-project retrieval"
            )
        if self.api_token is not None and len(self.api_token) < 32:
            raise ValueError("ATLAS_API_TOKEN must contain at least 32 characters")
        ollama_url = urlparse(self.ollama_base_url)
        if ollama_url.scheme != "http" or ollama_url.hostname not in {
            "127.0.0.1",
            "localhost",
            "::1",
        }:
            raise ValueError("ATLAS_OLLAMA_BASE_URL must point to a local HTTP Ollama service")
        if self.llm_provider not in {"ollama", "remote"}:
            raise ValueError("ATLAS_LLM_PROVIDER must be ollama or remote")
        if self.llm_provider == "remote":
            if not self.allow_remote_inference:
                raise ValueError("ATLAS_ALLOW_REMOTE_INFERENCE must be true for remote chat")
            if not self.remote_llm_base_url:
                raise ValueError("ATLAS_REMOTE_LLM_BASE_URL is required for remote chat")
            remote_url = urlparse(self.remote_llm_base_url)
            if remote_url.scheme != "https" or not remote_url.hostname:
                raise ValueError("ATLAS_REMOTE_LLM_BASE_URL must be an absolute HTTPS URL")
            if not self.remote_llm_model:
                raise ValueError("ATLAS_REMOTE_LLM_MODEL is required for remote chat")
            if self.remote_llm_api_token is None or len(self.remote_llm_api_token) < 32:
                raise ValueError("ATLAS_REMOTE_LLM_TOKEN must contain at least 32 characters")
            if (
                not math.isfinite(self.remote_llm_timeout_seconds)
                or self.remote_llm_timeout_seconds <= 0
            ):
                raise ValueError("ATLAS_REMOTE_LLM_TIMEOUT_SECONDS must be finite and positive")
        if (
            not math.isfinite(self.llm_timeout_seconds)
            or not math.isfinite(self.embedding_timeout_seconds)
            or self.llm_timeout_seconds <= 0
            or self.embedding_timeout_seconds <= 0
        ):
            raise ValueError("Model timeouts must be finite and positive")
        if self.max_context_chars < 1000:
            raise ValueError("ATLAS_MAX_CONTEXT_CHARS must be at least 1000")
        if self.max_history_messages < 1:
            raise ValueError("ATLAS_MAX_HISTORY_MESSAGES must be at least 1")
        if self.num_ctx < 256 or self.num_predict < 1:
            raise ValueError("Model context and generation token limits are invalid")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("ATLAS_TEMPERATURE must be between 0 and 2")
        if self.api_host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("ATLAS_API_HOST must remain loopback-only for the local MVP")
        if self.log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("ATLAS_LOG_LEVEL is invalid")
        for name, value in {
            "ATLAS_RAG_FAISS_CANDIDATES": self.rag_faiss_candidates,
            "ATLAS_RAG_BM25_CANDIDATES": self.rag_bm25_candidates,
            "ATLAS_RAG_RRF_K": self.rag_rrf_k,
        }.items():
            if value < 1:
                raise ValueError(f"{name} must be positive")
        if (
            not math.isfinite(self.rag_faiss_weight)
            or not math.isfinite(self.rag_bm25_weight)
            or self.rag_faiss_weight <= 0
            or self.rag_bm25_weight <= 0
        ):
            raise ValueError("RAG fusion weights must be finite and positive")
        if self.rag_reranker_device not in {"cpu", "cuda", "adaptive"}:
            raise ValueError("ATLAS_RAG_RERANKER_DEVICE must be cpu, cuda or adaptive")
        if self.rag_expected_chunks is not None and self.rag_expected_chunks < 1:
            raise ValueError("ATLAS_RAG_EXPECTED_CHUNKS must be positive or disabled")
        if self.rag_expected_dimension is not None and self.rag_expected_dimension < 1:
            raise ValueError("ATLAS_RAG_EXPECTED_DIMENSION must be positive or disabled")

    def prepare_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "memory").mkdir(parents=True, exist_ok=True)
