"""Read-only adapter around the supplied Hybrid RAG implementation.

The upstream implementation remains immutable. Only its Python scripts are copied
into Atlas's private runtime directory; FAISS and metadata are loaded in place from
the same protected directory. No index building or embedding regeneration occurs.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import math
import shutil
import sys
import threading
import time
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import urlparse

from atlas.core.models import RetrievedDocument

logger = logging.getLogger(__name__)


class KnowledgeEngineUnavailable(RuntimeError):
    """The protected Hybrid RAG runtime could not be initialized."""


class KnowledgeRetrievalError(RuntimeError):
    """A live retrieval failed after the Hybrid RAG runtime was initialized."""


class HybridRAGAdapter:
    """Adapter to the real ``rag_pro.ProEngine`` interface.

    Defaults reflect the selected configuration in the supplied optimization
    campaign (RRF K=20, BM25 weight=2, BGE reranker). They are Atlas runtime
    settings; upstream ``rag_assistant.py`` defaults are never rewritten.
    """

    REQUIRED_SCRIPTS = (
        "rag_assistant.py",
        "rag_pro.py",
        "project_paths.py",
        "memory_manager.py",
    )

    def __init__(
        self,
        source_root: Path,
        index_dir: Path,
        runtime_root: Path,
        *,
        ollama_base_url: str = "http://127.0.0.1:11434",
        llm_model: str = "qwen3-rag:8b",
        embedding_model: str = "nomic-embed-text:latest",
        top_k: int = 7,
        faiss_candidates: int = 60,
        bm25_candidates: int = 60,
        rrf_k: int = 20,
        w_faiss: float = 1.0,
        w_bm25: float = 2.0,
        glossary: bool = True,
        tokenizer_v2: bool = False,
        project_kb: bool = False,
        project_scoped_kb_enabled: bool = False,
        project_scoped_cache_dir: Path | None = None,
        project_scoped_embedder: Any | None = None,
        project_scoped_batch_embedder: Any | None = None,
        reranker_model: str | None = "BAAI/bge-reranker-base",
        reranker_device: str = "adaptive",
        rerank_pool: int = 30,
        expected_chunks: int | None = 24_215,
        expected_dimension: int | None = 768,
        connect_timeout: float = 10.0,
        embedding_timeout: float = 180.0,
    ) -> None:
        self.source_root = Path(source_root).resolve()
        self.index_dir = Path(index_dir).resolve()
        self.runtime_root = Path(runtime_root).resolve()
        self.ollama_base_url = self._validate_ollama_url(ollama_base_url)
        self.llm_model = llm_model.strip()
        self.embedding_model = embedding_model.strip()
        if not self.llm_model or not self.embedding_model:
            raise ValueError("llm_model and embedding_model must be non-empty")
        self.top_k = self._positive_int("top_k", top_k)
        self.faiss_candidates = self._positive_int("faiss_candidates", faiss_candidates)
        self.bm25_candidates = self._positive_int("bm25_candidates", bm25_candidates)
        self.rrf_k = self._positive_int("rrf_k", rrf_k)
        self.w_faiss = self._positive_float("w_faiss", w_faiss)
        self.w_bm25 = self._positive_float("w_bm25", w_bm25)
        self.glossary = bool(glossary)
        self.tokenizer_v2 = bool(tokenizer_v2)
        self.project_kb = bool(project_kb)
        if self.project_kb:
            raise ValueError(
                "Legacy vendor ProjectKB is not project-isolated and must remain disabled; "
                "use project_scoped_kb_enabled instead"
            )
        self.project_scoped_kb_enabled = bool(project_scoped_kb_enabled)
        self.project_scoped_cache_dir = Path(
            project_scoped_cache_dir or (self.runtime_root / "project_scoped_kb")
        ).resolve()
        self.project_scoped_embedder = project_scoped_embedder
        self.project_scoped_batch_embedder = project_scoped_batch_embedder
        self._project_scoped_store: Any = None
        self.last_project_diagnostics: dict[str, Any] = {"status": "disabled"}
        self._reranker_trace: dict[str, Any] = {}
        self.reranker_stage_ms: float | None = None
        self.reranker_model = reranker_model.strip() if reranker_model else None
        self.reranker_device = reranker_device
        if reranker_device not in {"cpu", "cuda", "adaptive"}:
            raise ValueError("reranker_device must be cpu, cuda or adaptive")
        self.rerank_pool = self._positive_int("rerank_pool", rerank_pool)
        self.expected_chunks = expected_chunks
        self.expected_dimension = expected_dimension
        self.connect_timeout = self._positive_float("connect_timeout", connect_timeout)
        self.embedding_timeout = self._positive_float("embedding_timeout", embedding_timeout)

        self._engine: Any = None
        self._base: ModuleType | None = None
        self._pro: ModuleType | None = None
        self._lock = threading.RLock()
        self.last_diagnostics: dict[str, Any] = {
            "status": "not_loaded",
            "source_root": str(self.source_root),
            "index_dir": str(self.index_dir),
        }

    @staticmethod
    def _positive_int(name: str, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
        return value

    @staticmethod
    def _positive_float(name: str, value: float) -> float:
        number = float(value)
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"{name} must be a finite positive number")
        return number

    @staticmethod
    def _validate_ollama_url(value: str) -> str:
        parsed = urlparse(value.rstrip("/"))
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("ollama_base_url must be a loopback HTTP URL")
        return value.rstrip("/")

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _prepare_runtime_copy(self) -> Path:
        source_scripts = self.source_root / "scripts"
        if not source_scripts.is_dir():
            raise KnowledgeEngineUnavailable(
                f"Hybrid RAG scripts directory not found: {source_scripts}. "
                "Configure ATLAS_RAG_SOURCE_DIR to the normalized source tree."
            )
        missing = [name for name in self.REQUIRED_SCRIPTS if not (source_scripts / name).is_file()]
        if missing:
            raise KnowledgeEngineUnavailable(
                "Hybrid RAG source tree is incomplete; missing scripts: " + ", ".join(missing)
            )

        runtime_scripts = self.runtime_root / "scripts"
        runtime_scripts.mkdir(parents=True, exist_ok=True)
        copied: dict[str, str] = {}
        for source in source_scripts.glob("*.py"):
            destination = runtime_scripts / source.name
            source_hash = self._sha256(source)
            if destination.exists():
                if self._sha256(destination) != source_hash:
                    raise KnowledgeEngineUnavailable(
                        f"Runtime copy differs from protected source: {destination}. "
                        "Refusing to overwrite automatically; remove the private runtime copy "
                        "after backing it up, then restart Atlas."
                    )
            else:
                shutil.copy2(source, destination)
            copied[source.name] = source_hash

        modelfile = self.source_root / "Modelfile"
        if modelfile.is_file():
            target = self.runtime_root / "Modelfile"
            if not target.exists():
                shutil.copy2(modelfile, target)
        self.last_diagnostics["runtime_script_sha256"] = copied
        return runtime_scripts

    def _import_runtime(self, scripts_dir: Path) -> tuple[ModuleType, ModuleType]:
        scripts_path = str(scripts_dir.resolve())
        if scripts_path not in sys.path:
            sys.path.insert(0, scripts_path)

        for name in ("rag_assistant", "project_paths", "memory_manager", "rag_pro"):
            existing = sys.modules.get(name)
            if existing is not None:
                raw_path = getattr(existing, "__file__", None)
                existing_path = Path(raw_path).resolve() if raw_path else None
                if existing_path is None or scripts_dir.resolve() not in existing_path.parents:
                    raise KnowledgeEngineUnavailable(
                        f"Python module name collision for {name}: {existing_path}. "
                        "Restart the Python process before loading another RAG source tree."
                    )

        try:
            # Import the base first, inject Atlas runtime paths and Ollama URL,
            # then import rag_pro so its module-level paths resolve correctly.
            base = importlib.import_module("rag_assistant")
            log_dir = self.runtime_root / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            for name, value in {
                "ROOT_DIR": self.runtime_root,
                "INDEX_DIR": self.index_dir,
                "INDEX_PATH": self.index_dir / "knowledge_base.faiss",
                "METADATA_PATH": self.index_dir / "metadata.jsonl",
                "OLLAMA_URL": self.ollama_base_url,
                "LLM_MODEL": self.llm_model,
                "EMBED_MODEL": self.embedding_model,
                "CONNECT_TIMEOUT": self.connect_timeout,
                "EMBED_READ_TIMEOUT": self.embedding_timeout,
                "LOG_DIR": log_dir,
                "INTERACTIONS_PATH": log_dir / "interactions.jsonl",
                "FEEDBACK_PATH": log_dir / "feedback.jsonl",
                "ERROR_LOG_PATH": log_dir / "assistant.log",
            }.items():
                setattr(base, name, value)
            pro = importlib.import_module("rag_pro")
            # Keep all mutable ProjectKB artifacts in Atlas's private runtime.
            # The supplied vendor cache is a protected input: when its signature
            # is stale, upstream _embed_chunks_cached() writes a rebuilt cache.
            # Pointing that writer at index_dir/project_kb.npz would therefore
            # overwrite the original artifact when ProjectKB is enabled.
            project_kb_cache = self.runtime_root / "cache" / "project_kb.npz"
            project_kb_cache.parent.mkdir(parents=True, exist_ok=True)
            for name, value in {
                "PROJECT_KB_DIR": self.runtime_root / "project_kb",
                "PROJECT_KB_CACHE": project_kb_cache,
            }.items():
                setattr(pro, name, value)
            return base, pro
        except KnowledgeEngineUnavailable:
            raise
        except Exception as exc:
            raise KnowledgeEngineUnavailable(
                f"Hybrid RAG modules/dependencies could not be imported: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _instrument_reranker_execution(self, engine: Any) -> None:
        """Record the device actually used by adaptive CrossEncoder predictions.

        CUDA visibility alone is not evidence that a reranker prediction ran on
        CUDA. This wrapper records successful `predict(device=...)` calls while
        preserving the upstream implementation and its fallback behavior.
        """
        original_method = getattr(engine, "_predict_reranker_adaptive", None)
        if not callable(original_method):
            return

        def traced_predict(model: Any, pairs: list[Any]) -> Any:
            original_predict = model.predict
            events: list[dict[str, Any]] = []

            def recording_predict(*args: Any, **kwargs: Any) -> Any:
                device = str(kwargs.get("device", "model-default"))
                started = time.perf_counter()
                try:
                    result = original_predict(*args, **kwargs)
                except Exception as exc:
                    events.append(
                        {
                            "device": device,
                            "success": False,
                            "error_type": type(exc).__name__,
                            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                        }
                    )
                    raise
                events.append(
                    {
                        "device": device,
                        "success": True,
                        "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                    }
                )
                return result

            model.predict = recording_predict
            try:
                return original_method(model, pairs)
            finally:
                model.predict = original_predict
                self.last_diagnostics["reranker_execution_events"] = events
                self.last_diagnostics["reranker_gpu_used"] = any(
                    event["device"] == "cuda" and event["success"] for event in events
                )
                self.last_diagnostics["reranker_cpu_fallback_used"] = any(
                    event["device"] == "cpu" and event["success"] for event in events
                )

        engine._predict_reranker_adaptive = traced_predict

    def load(self) -> None:
        with self._lock:
            if self._engine is not None:
                return
            faiss_path = self.index_dir / "knowledge_base.faiss"
            metadata_path = self.index_dir / "metadata.jsonl"
            if not faiss_path.is_file() or not metadata_path.is_file():
                raise KnowledgeEngineUnavailable(
                    "The FAISS index and metadata must exist together in the "
                    "same protected directory. "
                    f"Index: {faiss_path.is_file()}, metadata: {metadata_path.is_file()}"
                )

            try:
                # Preflight dependencies before importing RAG modules that import
                # these packages at module scope, for an actionable error message.
                import faiss  # noqa: F401
                import numpy  # noqa: F401
                import requests  # noqa: F401
                from rank_bm25 import BM25Okapi  # noqa: F401
            except Exception as exc:
                raise KnowledgeEngineUnavailable(
                    "Missing Hybrid RAG dependencies. Install PROJECT ATLAS with "
                    "the 'rag' extra (faiss-cpu, numpy, rank-bm25, requests): "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

            scripts_dir = self._prepare_runtime_copy()
            base, pro = self._import_runtime(scripts_dir)
            try:
                index = base.load_vector_index()
                metadata = base.load_metadata()
                base.validate_knowledge_base(index, metadata)
                if self.expected_chunks is not None and len(metadata) != self.expected_chunks:
                    raise ValueError(
                        f"Expected {self.expected_chunks} metadata rows, found {len(metadata)}"
                    )
                if self.expected_dimension is not None and int(index.d) != self.expected_dimension:
                    raise ValueError(
                        f"Expected FAISS dimension {self.expected_dimension}, found {index.d}"
                    )
                config = pro.ProConfig(
                    faiss_candidates=self.faiss_candidates,
                    bm25_candidates=self.bm25_candidates,
                    rrf_k=self.rrf_k,
                    w_faiss=self.w_faiss,
                    w_bm25=self.w_bm25,
                    top_k=self.top_k,
                    glossary=self.glossary,
                    tokenizer_v2=self.tokenizer_v2,
                    project_kb=self.project_kb,
                    rerank_model=self.reranker_model,
                    rerank_device=self.reranker_device,
                    rerank_pool=self.rerank_pool,
                )
                if hasattr(config, "trace_fused_top"):
                    # ProConfig is frozen: create a replacement instance.
                    config = type(config)(
                        **{
                            **vars(config),
                            "trace_fused_top": min(
                                self.faiss_candidates + self.bm25_candidates,
                                240,
                            ),
                        }
                    )
                engine = pro.ProEngine(index, metadata, config)
                self._instrument_rank_pipeline(engine)
                if self.reranker_device == "adaptive":
                    self._instrument_reranker_execution(engine)
                corpus_size = getattr(engine.bm25, "corpus_size", None)
                if corpus_size is not None and int(corpus_size) != len(metadata):
                    raise ValueError(
                        f"BM25 corpus mismatch: expected {len(metadata)}, found {corpus_size}"
                    )
            except Exception as exc:
                raise KnowledgeEngineUnavailable(
                    f"Existing Hybrid RAG could not initialize: {type(exc).__name__}: {exc}"
                ) from exc

            self._base = base
            self._pro = pro
            self._engine = engine
            self.last_diagnostics = {
                **self.last_diagnostics,
                "status": "loaded",
                "reranker_execution_events": [],
                "reranker_gpu_used": False,
                "reranker_cpu_fallback_used": False,
                "faiss_index_path": str(faiss_path),
                "metadata_path": str(metadata_path),
                "faiss_vectors": int(index.ntotal),
                "faiss_dimension": int(index.d),
                "metadata_rows": len(metadata),
                "bm25_corpus_size": int(corpus_size) if corpus_size is not None else None,
                "ollama_base_url": self.ollama_base_url,
                "llm_model": self.llm_model,
                "embedding_model": self.embedding_model,
                "runtime_config": {
                    "top_k": self.top_k,
                    "faiss_candidates": self.faiss_candidates,
                    "bm25_candidates": self.bm25_candidates,
                    "rrf_k": self.rrf_k,
                    "w_faiss": self.w_faiss,
                    "w_bm25": self.w_bm25,
                    "glossary": self.glossary,
                    "tokenizer_v2": self.tokenizer_v2,
                    "project_kb": self.project_kb,
                    "project_scoped_kb_enabled": self.project_scoped_kb_enabled,
                    "project_scoped_cache_dir": str(self.project_scoped_cache_dir),
                    "reranker_model": self.reranker_model,
                    "reranker_device": self.reranker_device,
                    "rerank_pool": self.rerank_pool,
                },
            }
            logger.info(
                "hybrid_rag_loaded",
                extra={
                    "event": "hybrid_rag_loaded",
                    "vectors": int(index.ntotal),
                    "dimension": int(index.d),
                    "metadata_rows": len(metadata),
                    "reranker": self.reranker_model or "disabled",
                },
            )

    def health(self) -> dict[str, Any]:
        """Return adapter readiness and the last verifiable retrieval diagnostics."""
        return dict(self.last_diagnostics)

    def system_prompt_addendum(self) -> str:
        """Expose code/configuration facts to Atlas's actual chat prompt.

        These are runtime implementation facts, not corpus evidence. The model is
        explicitly instructed not to attach [Sx] document citations to this block.
        """
        return (
            "\nVERIFIED ATLAS RETRIEVAL IMPLEMENTATION FACTS (runtime configuration):\n"
            "Atlas hybrid retrieval uses weighted Reciprocal Rank Fusion (RRF). "
            "For a document d: score(d) = w_faiss/(k + rank_faiss(d)) + "
            "w_bm25/(k + rank_bm25(d)); a missing rank contributes zero. Ranks are 1-based. "
            f"The active configuration is k={self.rrf_k}, w_faiss={self.w_faiss:g}, "
            f"w_bm25={self.w_bm25:g}, FAISS candidates={self.faiss_candidates}, "
            f"BM25 candidates={self.bm25_candidates}, top_k={self.top_k}. "
            "The textbook unweighted RRF is the same sum with all source weights equal to 1. "
            "Distinguish the textbook formula from Atlas's weighted runtime variant. "
            "These values are supplied by the loaded application configuration, not retrieved "
            "documents: do not cite them with [Sx]. Cite retrieved documents only for claims "
            "those exact passages support. If a retrieved passage does not establish a fact, "
            "say that it is not supported by the corpus.\n"
            + (
                "Project-scoped retrieval, when enabled for a selected project, uses a separate "
                "per-project embedding cache with dense cosine retrieval plus BM25 and weighted "
                "RRF; it is not the shared FAISS index.\n"
                if self.project_scoped_kb_enabled
                else ""
            )
        )

    def _instrument_rank_pipeline(self, engine: Any) -> None:
        """Capture distinct pre-rerank and post-rerank orders without editing vendor code."""
        original = getattr(engine, "_rerank", None)
        if not callable(original):
            return

        def to_trace(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [
                {
                    "id": row.get("metadata_index"),
                    "rrf_score": row.get("rrf_score"),
                    "rerank_score": row.get("rerank_score"),
                    "reranker_applied": row.get("rerank_score") is not None,
                    "faiss_rank": row.get("faiss_rank"),
                    "bm25_rank": row.get("bm25_rank"),
                }
                for row in rows
            ]

        def traced_rerank(question: str, fused: list[dict[str, Any]]) -> list[dict[str, Any]]:
            before = to_trace(fused)
            started = time.perf_counter()
            ranked = original(question, fused)
            elapsed_ms = (time.perf_counter() - started) * 1000
            after = to_trace(ranked)
            self.reranker_stage_ms = round(elapsed_ms, 3)
            self._reranker_trace = {
                "rrf_ranked_top": [dict(row, rank=index) for index, row in enumerate(before, 1)],
                "reranked_top": [dict(row, rank=index) for index, row in enumerate(after, 1)],
                "reranker_stage_ms": self.reranker_stage_ms,
                "reranker_pool_size": min(len(before), self.rerank_pool),
            }
            return ranked

        engine._rerank = traced_rerank

    def retrieve_project(
        self, query: str, project_id: str, project_root: Path | str, top_k: int = 3
    ) -> list[RetrievedDocument]:
        """Retrieve only documents rooted in the selected project namespace."""
        if not self.project_scoped_kb_enabled:
            self.last_project_diagnostics = {"status": "disabled", "project_scope_applied": False}
            return []
        if self.project_scoped_embedder is None:
            raise KnowledgeEngineUnavailable(
                "Project-scoped KB is enabled but no local embedding function was configured"
            )
        from atlas.knowledge.project_scoped import ProjectScopedKnowledge

        with self._lock:
            if self._project_scoped_store is None:
                self._project_scoped_store = ProjectScopedKnowledge(
                    cache_root=self.project_scoped_cache_dir,
                    embedder=self.project_scoped_embedder,
                    batch_embedder=self.project_scoped_batch_embedder,
                    embedding_model=self.embedding_model,
                    w_dense=self.w_faiss,
                    w_bm25=self.w_bm25,
                    rrf_k=self.rrf_k,
                )
            documents = self._project_scoped_store.retrieve(
                query, project_id, project_root, top_k=top_k
            )
            self.last_project_diagnostics = dict(self._project_scoped_store.last_diagnostics)
            return documents

    def refresh_project(self, project_id: str, project_root: Path | str) -> dict[str, Any]:
        """Explicitly (re)build one project's embeddings and cache namespace."""
        if not self.project_scoped_kb_enabled:
            raise KnowledgeEngineUnavailable(
                "Project-scoped KB is disabled; set ATLAS_PROJECT_SCOPED_KB_ENABLED=true "
                "only for an approved isolated test"
            )
        if self.project_scoped_embedder is None:
            raise KnowledgeEngineUnavailable("Project-scoped embedding client is not configured")
        from atlas.knowledge.project_scoped import ProjectScopedKnowledge

        with self._lock:
            if self._project_scoped_store is None:
                self._project_scoped_store = ProjectScopedKnowledge(
                    cache_root=self.project_scoped_cache_dir,
                    embedder=self.project_scoped_embedder,
                    batch_embedder=self.project_scoped_batch_embedder,
                    embedding_model=self.embedding_model,
                    w_dense=self.w_faiss,
                    w_bm25=self.w_bm25,
                    rrf_k=self.rrf_k,
                )
            result = self._project_scoped_store.refresh_project(project_id, project_root)
            self.last_project_diagnostics = dict(result)
            return dict(result)

    def retrieve(
        self, query: str, project_id: str | None = None, top_k: int = 7
    ) -> list[RetrievedDocument]:
        if not isinstance(query, str) or not query.strip():
            return []
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        with self._lock:
            self.load()
            assert self._engine is not None
            self.last_diagnostics.update(
                {
                    "reranker_execution_events": [],
                    "reranker_gpu_used": False,
                    "reranker_cpu_fallback_used": False,
                }
            )
            self._reranker_trace = {}
            self.reranker_stage_ms = None
            retrieval_started = time.perf_counter()
            try:
                retrieval = self._engine.retrieve(query)
            except Exception as exc:
                self.last_diagnostics = {
                    **self.last_diagnostics,
                    "status": "retrieval_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                raise KnowledgeRetrievalError(
                    f"Hybrid RAG retrieval failed: {type(exc).__name__}: {exc}"
                ) from exc

            trace = {
                **self.last_diagnostics,
                **dict(getattr(retrieval, "trace", {}) or {}),
            }
            retrieval_total_ms = (time.perf_counter() - retrieval_started) * 1000
            raw_fused_top = list(trace.get("fused_top", []))
            reranker_loaded = getattr(self._engine, "_reranker", None) is not None
            reranker_failed = bool(getattr(self._engine, "_reranker_failed", False))
            captured_rrf = self._reranker_trace.get("rrf_ranked_top", [])
            captured_reranked = self._reranker_trace.get("reranked_top", [])

            # The instrumented _rerank wrapper observes the complete candidate
            # list immediately before and after the cross-encoder. Prefer these
            # full snapshots; vendor fused_top is intentionally truncated and
            # represents the post-rerank order when reranking is active.
            if captured_rrf and captured_reranked:
                rrf_ranked_top = [dict(row) for row in captured_rrf]
                reranked_top = [dict(row) for row in captured_reranked]
            else:
                rrf_order = sorted(
                    raw_fused_top,
                    key=lambda row: (-float(row.get("rrf", 0.0)), int(row.get("id", -1))),
                )
                rrf_ranked_top = [dict(row, rank=index) for index, row in enumerate(rrf_order, 1)]
                reranked_top = [
                    dict(row, rank=index, reranker_applied=False)
                    for index, row in enumerate(raw_fused_top, 1)
                ]

            reranked_by_id = {
                int(row["id"]): row
                for row in reranked_top
                if row.get("id") is not None and row.get("reranker_applied") is True
            }
            fused_size = int(trace.get("fused_size", len(raw_fused_top)))
            trace.update(
                {
                    "rrf_ranked_top": rrf_ranked_top,
                    "reranked_top": reranked_top,
                    "reranker_applied": bool(reranked_by_id),
                    "reranker_pool_size": len(reranked_by_id),
                    "trace_candidate_set_complete": (
                        len(rrf_ranked_top) == fused_size and len(reranked_top) == fused_size
                    ),
                    "retrieval_total_ms": round(retrieval_total_ms, 3),
                    "reranker_stage_ms": self.reranker_stage_ms,
                }
            )
            trace.update(
                {
                    "status": "retrieved",
                    "faiss_vectors": self.last_diagnostics.get("faiss_vectors"),
                    "metadata_rows": self.last_diagnostics.get("metadata_rows"),
                    "reranker_loaded": reranker_loaded,
                    "reranker_failed": reranker_failed,
                    "project_filter": {
                        "requested_project_id": project_id,
                        "applied": False if project_id else None,
                        "reason": (
                            "The upstream ProEngine interface has no project_id filter. "
                            "Results are corpus-wide; project memory/file scoping remains separate."
                            if project_id
                            else None
                        ),
                    },
                }
            )
            self.last_diagnostics = trace

            documents: list[RetrievedDocument] = []
            for rank, row in enumerate(retrieval.documents[: min(top_k, self.top_k)], start=1):
                metadata = row.get("metadata", {})
                if not isinstance(metadata, dict):
                    continue
                repository = str(metadata.get("repository") or "unknown")
                relative_path = str(metadata.get("relative_path") or "unknown")
                chunk_id = str(
                    metadata.get("chunk_id")
                    or f"{repository}:{relative_path}:{row.get('metadata_index', rank - 1)}"
                )
                metadata_index = row.get("metadata_index")
                rrf_rank_map = {
                    int(item["id"]): int(item["rank"])
                    for item in trace.get("rrf_ranked_top", [])
                    if item.get("id") is not None
                }
                rerank_rank_map = {
                    int(item["id"]): int(item["rank"])
                    for item in trace.get("reranked_top", [])
                    if item.get("id") is not None and item.get("reranker_applied") is True
                }
                atlas_retrieval = {
                    "rank": rank,
                    "rrf_rank": rrf_rank_map.get(int(metadata_index))
                    if metadata_index is not None
                    else None,
                    "rerank_rank": rerank_rank_map.get(int(metadata_index))
                    if metadata_index is not None
                    else None,
                    "metadata_index": metadata_index,
                    "faiss_rank": row.get("faiss_rank"),
                    "bm25_rank": row.get("bm25_rank"),
                    "bm25_score": row.get("bm25_score"),
                    "similarity": row.get("similarity"),
                    "rrf_score": row.get("rrf_score"),
                    "rerank_score": row.get("rerank_score"),
                    "intent": getattr(retrieval, "intent", None),
                }
                enriched_metadata = {
                    **metadata,
                    "atlas_retrieval": atlas_retrieval,
                    "citation_id": f"S{rank}",
                }
                documents.append(
                    RetrievedDocument(
                        chunk_id=chunk_id,
                        content=str(metadata.get("content", "")),
                        source=f"{repository}/{relative_path}",
                        score=(
                            float(row["rerank_score"])
                            if row.get("rerank_score") is not None
                            else (
                                float(row["rrf_score"])
                                if row.get("rrf_score") is not None
                                else None
                            )
                        ),
                        metadata=enriched_metadata,
                    )
                )
            self.last_diagnostics["returned_documents"] = len(documents)
            self.last_diagnostics["citations"] = [
                {
                    "citation_id": f"S{index}",
                    "chunk_id": document.chunk_id,
                    "source": document.source,
                }
                for index, document in enumerate(documents, 1)
            ]
            return documents
