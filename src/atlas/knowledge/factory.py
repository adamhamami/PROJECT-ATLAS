"""Single source of truth for constructing the configured Knowledge Engine."""

from __future__ import annotations

from atlas.config import Settings
from atlas.knowledge.hybrid_rag_adapter import HybridRAGAdapter
from atlas.knowledge.interface import EmptyKnowledgeEngine, KnowledgeEngine
from atlas.llm.ollama_client import OllamaClient


def create_knowledge_engine(settings: Settings) -> KnowledgeEngine:
    if not settings.rag_enabled:
        return EmptyKnowledgeEngine()
    embedding_client = OllamaClient(
        base_url=settings.ollama_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
        embedding_timeout_seconds=settings.embedding_timeout_seconds,
    )
    return HybridRAGAdapter(
        source_root=settings.rag_source_dir,
        index_dir=settings.rag_index_dir,
        runtime_root=settings.data_dir / "rag_runtime",
        ollama_base_url=settings.ollama_base_url,
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
        top_k=7,
        faiss_candidates=settings.rag_faiss_candidates,
        bm25_candidates=settings.rag_bm25_candidates,
        rrf_k=settings.rag_rrf_k,
        w_faiss=settings.rag_faiss_weight,
        w_bm25=settings.rag_bm25_weight,
        glossary=settings.rag_glossary,
        tokenizer_v2=settings.rag_tokenizer_v2,
        project_kb=settings.rag_project_kb,
        project_scoped_kb_enabled=settings.project_scoped_kb_enabled,
        project_scoped_cache_dir=settings.data_dir / "rag_runtime" / "project_scoped_kb",
        project_scoped_embedder=lambda text: embedding_client.embed(text, settings.embedding_model),
        project_scoped_batch_embedder=lambda texts: embedding_client.embed_many(
            texts, settings.embedding_model
        ),
        reranker_model=settings.rag_reranker_model,
        reranker_device=settings.rag_reranker_device,
        expected_chunks=settings.rag_expected_chunks,
        expected_dimension=settings.rag_expected_dimension,
        embedding_timeout=settings.embedding_timeout_seconds,
    )
