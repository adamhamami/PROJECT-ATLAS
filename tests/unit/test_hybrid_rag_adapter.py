from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from atlas.knowledge.hybrid_rag_adapter import (
    HybridRAGAdapter,
    KnowledgeEngineUnavailable,
)

REQUIRED = ("rag_assistant.py", "rag_pro.py", "project_paths.py", "memory_manager.py")


def make_source_tree(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "source"
    scripts = source / "scripts"
    scripts.mkdir(parents=True)
    for name in REQUIRED:
        (scripts / name).write_text(f"# immutable {name}\n", encoding="utf-8")
    (source / "Modelfile").write_text("FROM qwen3:8b\n", encoding="utf-8")
    return source, scripts


def test_adapter_copies_runtime_scripts_without_touching_vendor_snapshot(tmp_path: Path) -> None:
    source, scripts = make_source_tree(tmp_path)
    original = scripts / "rag_assistant.py"
    adapter = HybridRAGAdapter(source, tmp_path / "indexes", tmp_path / "runtime")
    runtime_scripts = adapter._prepare_runtime_copy()
    assert (runtime_scripts / "rag_assistant.py").read_text(encoding="utf-8") == original.read_text(
        encoding="utf-8"
    )
    assert original.read_text(encoding="utf-8") == "# immutable rag_assistant.py\n"
    assert all((runtime_scripts / name).is_file() for name in REQUIRED)


def test_adapter_refuses_to_overwrite_modified_runtime_copy(tmp_path: Path) -> None:
    source, scripts = make_source_tree(tmp_path)
    runtime = tmp_path / "runtime" / "scripts"
    runtime.mkdir(parents=True)
    (runtime / "rag_assistant.py").write_text("# modified runtime\n", encoding="utf-8")
    adapter = HybridRAGAdapter(source, tmp_path / "indexes", tmp_path / "runtime")
    with pytest.raises(KnowledgeEngineUnavailable, match="Refusing to overwrite"):
        adapter._prepare_runtime_copy()


def test_adapter_requires_index_and_metadata_as_a_pair(tmp_path: Path) -> None:
    source, _ = make_source_tree(tmp_path)
    index_dir = tmp_path / "indexes"
    index_dir.mkdir()
    (index_dir / "knowledge_base.faiss").write_bytes(b"index")
    adapter = HybridRAGAdapter(source, index_dir, tmp_path / "runtime")
    with pytest.raises(KnowledgeEngineUnavailable, match="must exist together"):
        adapter.load()


def test_adapter_validates_local_ollama_url_and_runtime_settings(tmp_path: Path) -> None:
    source, _ = make_source_tree(tmp_path)
    with pytest.raises(ValueError, match="loopback"):
        HybridRAGAdapter(
            source, tmp_path / "indexes", tmp_path / "runtime", ollama_base_url="http://example.com"
        )
    adapter = HybridRAGAdapter(
        source,
        tmp_path / "indexes",
        tmp_path / "runtime",
        rrf_k=20,
        w_faiss=1.0,
        w_bm25=2.0,
        reranker_device="adaptive",
    )
    assert adapter.rrf_k == 20
    assert adapter.w_bm25 == 2.0
    assert adapter.reranker_device == "adaptive"


def test_adapter_records_actual_successful_reranker_prediction_device(tmp_path: Path) -> None:
    class FakeReranker:
        def predict(self, pairs, **kwargs):
            assert kwargs["device"] == "cuda"
            return [0.9 for _ in pairs]

    class FakeEngine:
        def _predict_reranker_adaptive(self, model, pairs):
            return model.predict(pairs, device="cuda")

    source, _ = make_source_tree(tmp_path)
    adapter = HybridRAGAdapter(source, tmp_path / "indexes", tmp_path / "runtime")
    engine = FakeEngine()
    adapter._instrument_reranker_execution(engine)
    scores = engine._predict_reranker_adaptive(FakeReranker(), [("q", "passage")])
    assert scores == [0.9]
    assert adapter.last_diagnostics["reranker_gpu_used"] is True
    assert adapter.last_diagnostics["reranker_execution_events"] == [
        {"device": "cuda", "success": True, "duration_ms": pytest.approx(0, abs=100)}
    ]


def test_real_proengine_contract_is_called_and_trace_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, scripts = make_source_tree(tmp_path)
    (scripts / "rag_assistant.py").write_text(
        """from pathlib import Path\nROOT_DIR = Path(__file__).resolve().parent.parent\nOLLAMA_URL = "http://localhost:11434"\nLLM_MODEL = "qwen3-rag:8b"\nEMBED_MODEL = "nomic-embed-text:latest"\nCONNECT_TIMEOUT = 10\nEMBED_READ_TIMEOUT = 180\nclass Index:\n    ntotal = 2\n    d = 3\ndef load_vector_index(): return Index()\ndef load_metadata(): return [\n {"content":"First passage content long enough", "repository":"repo-a", "relative_path":"a.md", "chunk_id":"a-1"},\n {"content":"Second passage content long enough", "repository":"repo-b", "relative_path":"b.md", "chunk_id":"b-1"}\n]\ndef validate_knowledge_base(index, metadata):\n    assert index.ntotal == len(metadata)\n""",  # noqa: E501
        encoding="utf-8",
    )
    (scripts / "rag_pro.py").write_text(
        """from dataclasses import dataclass\nfrom types import SimpleNamespace\nimport rag_assistant as base\n@dataclass\nclass ProConfig:\n    faiss_candidates: int = 60\n    bm25_candidates: int = 60\n    rrf_k: int = 20\n    w_faiss: float = 1.0\n    w_bm25: float = 2.0\n    top_k: int = 7\n    glossary: bool = True\n    tokenizer_v2: bool = False\n    project_kb: bool = False\n    rerank_model: str | None = None\n    rerank_device: str = "adaptive"\n    rerank_pool: int = 30\nclass ProEngine:\n    def __init__(self, index, metadata, cfg):\n        self.index, self.metadata, self.cfg = index, metadata, cfg\n        self.bm25 = SimpleNamespace(corpus_size=len(metadata))\n        self._reranker = None\n        self._reranker_failed = False\n    def retrieve(self, query):\n        return SimpleNamespace(\n            intent="concept",\n            trace={"faiss":[{"id":0,"rank":1}], "bm25":[{"id":1,"rank":1}], "fused_size":2},\n            documents=[{"metadata":self.metadata[0], "metadata_index":0, "faiss_rank":1, "bm25_rank":None, "rrf_score":0.05},\n                       {"metadata":self.metadata[1], "metadata_index":1, "faiss_rank":None, "bm25_rank":1, "rrf_score":0.04}]\n        )\n""",  # noqa: E501
        encoding="utf-8",
    )
    # Import sentinels only: this test verifies adapter wiring, not real FAISS/BM25.
    monkeypatch.setitem(sys.modules, "faiss", types.ModuleType("faiss"))
    bm25_module = types.ModuleType("rank_bm25")
    bm25_module.BM25Okapi = type("BM25Okapi", (), {})
    monkeypatch.setitem(sys.modules, "rank_bm25", bm25_module)
    for module_name in REQUIRED:
        monkeypatch.delitem(sys.modules, module_name.removesuffix(".py"), raising=False)

    adapter = HybridRAGAdapter(
        source,
        tmp_path / "indexes",
        tmp_path / "runtime",
        ollama_base_url="http://127.0.0.1:11435",
        llm_model="qwen3-rag:8b",
        embedding_model="nomic-embed-text:latest",
        expected_chunks=2,
        expected_dimension=3,
        reranker_model=None,
    )
    (tmp_path / "indexes").mkdir()
    (tmp_path / "indexes" / "knowledge_base.faiss").write_bytes(b"simulated faiss file")
    (tmp_path / "indexes" / "metadata.jsonl").write_text(
        json.dumps({"content": "x"}) + "\n", encoding="utf-8"
    )
    docs = adapter.retrieve("test query", top_k=2, project_id="atlas-project")
    assert len(docs) == 2
    assert docs[0].chunk_id == "a-1"
    assert docs[0].source == "repo-a/a.md"
    assert docs[0].metadata["citation_id"] == "S1"
    assert adapter.last_diagnostics["faiss"]
    assert adapter.last_diagnostics["runtime_config"]["rrf_k"] == 20
    assert adapter.last_diagnostics["project_filter"]["applied"] is False
    assert adapter._base.OLLAMA_URL == "http://127.0.0.1:11435"
    assert adapter._base.LLM_MODEL == "qwen3-rag:8b"
    assert adapter._base.EMBED_MODEL == "nomic-embed-text:latest"
    assert adapter._engine.cfg.rrf_k == 20
    assert adapter._engine.cfg.w_bm25 == 2.0
    assert adapter._pro.PROJECT_KB_DIR == tmp_path / "runtime" / "project_kb"
    assert adapter._pro.PROJECT_KB_CACHE == tmp_path / "runtime" / "cache" / "project_kb.npz"
    assert adapter._pro.PROJECT_KB_CACHE != tmp_path / "indexes" / "project_kb.npz"


def test_adapter_records_distinct_rrf_and_reranker_orders(tmp_path: Path):
    class FakeEngine:
        def _rerank(self, question, rows):
            # Cross-encoder reorders the first two docs by the synthetic score.
            return sorted(rows, key=lambda item: item["rerank_score"], reverse=True)

    source, _ = make_source_tree(tmp_path)
    adapter = HybridRAGAdapter(source, tmp_path / "indexes", tmp_path / "runtime")
    engine = FakeEngine()
    adapter._instrument_rank_pipeline(engine)
    input_rows = [
        {"metadata_index": 10, "rrf_score": 0.05, "rerank_score": 0.1},
        {"metadata_index": 11, "rrf_score": 0.04, "rerank_score": 0.9},
    ]
    result = engine._rerank("q", input_rows)
    assert [row["metadata_index"] for row in result] == [11, 10]
    assert [row["id"] for row in adapter._reranker_trace["rrf_ranked_top"]] == [10, 11]
    assert [row["id"] for row in adapter._reranker_trace["reranked_top"]] == [11, 10]
    assert adapter._reranker_trace["reranker_pool_size"] == 2


def test_adapter_runtime_addendum_describes_active_weighted_rrf(tmp_path: Path):
    source, _ = make_source_tree(tmp_path)
    adapter = HybridRAGAdapter(
        source,
        tmp_path / "indexes",
        tmp_path / "runtime",
        rrf_k=23,
        w_faiss=1.5,
        w_bm25=2.5,
    )
    addendum = adapter.system_prompt_addendum()
    assert "k=23" in addendum
    assert "w_faiss=1.5" in addendum
    assert "w_bm25=2.5" in addendum
    assert "do not cite them with [Sx]" in addendum


def test_adapter_trace_marks_only_cross_encoder_scored_candidates(tmp_path: Path):
    class FakeEngine:
        def _rerank(self, question, rows):
            pool = rows[:2]
            pool[0]["rerank_score"] = 0.1
            pool[1]["rerank_score"] = 0.9
            return sorted(pool, key=lambda item: item["rerank_score"], reverse=True) + rows[2:]

    source, _ = make_source_tree(tmp_path)
    adapter = HybridRAGAdapter(source, tmp_path / "indexes", tmp_path / "runtime", rerank_pool=2)
    engine = FakeEngine()
    adapter._instrument_rank_pipeline(engine)
    rows = [
        {"metadata_index": 10, "rrf_score": 0.05},
        {"metadata_index": 11, "rrf_score": 0.04},
        {"metadata_index": 12, "rrf_score": 0.03},
        {"metadata_index": 13, "rrf_score": 0.02},
    ]
    engine._rerank("q", rows)
    trace = adapter._reranker_trace
    assert [row["id"] for row in trace["rrf_ranked_top"]] == [10, 11, 12, 13]
    assert [row["id"] for row in trace["reranked_top"]] == [11, 10, 12, 13]
    assert [row["reranker_applied"] for row in trace["reranked_top"]] == [True, True, False, False]
    assert trace["reranker_pool_size"] == 2
