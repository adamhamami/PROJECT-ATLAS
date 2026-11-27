from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAG_SCRIPTS = PROJECT_ROOT / "vendor" / "hybrid_rag_source_normalized" / "scripts"
if str(RAG_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(RAG_SCRIPTS))


def _install_import_shims() -> None:
    """Allow importing the pure ranking logic without FAISS/BM25 at test time."""
    try:
        importlib.import_module("faiss")
    except ImportError:
        faiss_stub = types.ModuleType("faiss")
        faiss_stub.read_index = lambda *_args, **_kwargs: None  # type: ignore[attr-defined]
        sys.modules["faiss"] = faiss_stub

    try:
        importlib.import_module("rank_bm25")
    except ImportError:
        rank_bm25_stub = types.ModuleType("rank_bm25")
        rank_bm25_stub.BM25Okapi = type("BM25Okapi", (), {})  # type: ignore[attr-defined]
        sys.modules["rank_bm25"] = rank_bm25_stub


_install_import_shims()
rag_pro = importlib.import_module("rag_pro")


def test_weighted_rrf_matches_the_standard_weighted_formula() -> None:
    score = rag_pro._weighted_rrf_score(
        2,
        3,
        rrf_k=20,
        w_faiss=1.0,
        w_bm25=2.0,
    )

    assert score == pytest.approx((1.0 / 22) + (2.0 / 23))


def test_weighted_rrf_uses_only_the_available_rank() -> None:
    faiss_only = rag_pro._weighted_rrf_score(3, None, rrf_k=20, w_faiss=1.0, w_bm25=2.0)
    bm25_only = rag_pro._weighted_rrf_score(None, 1, rrf_k=20, w_faiss=1.0, w_bm25=2.0)

    assert faiss_only == pytest.approx(1.0 / 23)
    assert bm25_only == pytest.approx(2.0 / 21)


def test_weighted_rrf_score_decreases_as_rank_gets_worse() -> None:
    first = rag_pro._weighted_rrf_score(1, None, rrf_k=20, w_faiss=1.0, w_bm25=2.0)
    second = rag_pro._weighted_rrf_score(2, None, rrf_k=20, w_faiss=1.0, w_bm25=2.0)
    tenth = rag_pro._weighted_rrf_score(10, None, rrf_k=20, w_faiss=1.0, w_bm25=2.0)

    assert first > second > tenth


@pytest.mark.parametrize(
    ("faiss_rank", "bm25_rank", "rrf_k", "w_faiss", "w_bm25"),
    [
        (0, None, 20, 1.0, 2.0),
        (None, -1, 20, 1.0, 2.0),
        (1, None, 0, 1.0, 2.0),
        (None, None, 20, 1.0, 2.0),
        (1, 2, 20, float("nan"), 2.0),
        (1, 2, 20, 1.0, 0.0),
    ],
)
def test_weighted_rrf_rejects_invalid_inputs(
    faiss_rank: int | None,
    bm25_rank: int | None,
    rrf_k: int,
    w_faiss: float,
    w_bm25: float,
) -> None:
    with pytest.raises(ValueError):
        rag_pro._weighted_rrf_score(
            faiss_rank,
            bm25_rank,
            rrf_k=rrf_k,
            w_faiss=w_faiss,
            w_bm25=w_bm25,
        )


def test_runtime_addendum_distinguishes_standard_and_atlas_weighted_rrf() -> None:
    cfg = rag_pro.ProConfig(rrf_k=20, w_faiss=1.0, w_bm25=2.0)
    prompt_note = rag_pro.build_rrf_runtime_addendum(cfg)

    assert "somme_i 1 / (k + rang_i(d))" in prompt_note
    assert "w_faiss / (k + rang_FAISS(d))" in prompt_note
    assert "w_bm25  / (k + rang_BM25(d))" in prompt_note
    assert "k=20, w_faiss=1.0" in prompt_note
    assert "ne doit pas être présentée comme telle" in prompt_note


class _FakeIndex:
    d = 2
    ntotal = 3

    def __init__(self, ids: list[int], scores: list[float]) -> None:
        self.ids = ids
        self.scores = scores

    def search(self, _query_vector: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray([self.scores[:k]], dtype=np.float32),
            np.asarray([self.ids[:k]], dtype=np.int64),
        )


class _FakeBM25:
    def __init__(self, scores: list[float]) -> None:
        self.scores = np.asarray(scores, dtype=np.float32)

    def get_scores(self, _tokens: list[str]) -> np.ndarray:
        return self.scores


def _metadata(count: int = 3) -> list[dict[str, Any]]:
    return [
        {
            "content": (
                f"Passage documentaire de test numéro {index}, "
                "suffisamment long pour être conservé."
            ),
            "repository": f"repo-{index}",
            "relative_path": f"document-{index}.md",
            "language": "fr",
        }
        for index in range(count)
    ]


def _make_engine(
    monkeypatch: pytest.MonkeyPatch,
    *,
    faiss_ids: list[int],
    faiss_scores: list[float],
    bm25_scores: list[float],
    w_faiss: float = 1.0,
    w_bm25: float = 2.0,
    faiss_candidates: int = 3,
    bm25_candidates: int = 3,
) -> Any:
    monkeypatch.setattr(
        rag_pro,
        "build_bm25",
        lambda _metadata, _tokenizer_v2: _FakeBM25(bm25_scores),
    )
    monkeypatch.setattr(
        rag_pro.base,
        "generate_query_embedding",
        lambda _query: np.asarray([[0.1, 0.2]], dtype=np.float32),
    )
    cfg = rag_pro.ProConfig(
        faiss_candidates=faiss_candidates,
        bm25_candidates=bm25_candidates,
        rrf_k=20,
        w_faiss=w_faiss,
        w_bm25=w_bm25,
        top_k=3,
        max_chunks_per_file=1,
        dedupe_jaccard=0.0,
        glossary=False,
        project_kb=False,
        rerank_model=None,
        trace_fused_top=10,
    )
    return rag_pro.ProEngine(
        _FakeIndex(faiss_ids, faiss_scores),
        _metadata(),
        cfg,
    )


def test_proengine_retrieve_uses_weighted_rrf_for_candidate_union(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _make_engine(
        monkeypatch,
        faiss_ids=[0, 1, 2],
        faiss_scores=[0.9, 0.8, 0.7],
        bm25_scores=[1.0, 3.0, 2.0],
    )

    result = engine.retrieve("RRF fusion ranking")
    ranked = result.trace["fused_top"]
    score_by_id = {item["id"]: item["rrf"] for item in ranked}

    assert score_by_id[0] == pytest.approx((1.0 / 21) + (2.0 / 23))
    assert score_by_id[1] == pytest.approx((1.0 / 22) + (2.0 / 21))
    assert score_by_id[2] == pytest.approx((1.0 / 23) + (2.0 / 22))
    assert [item["id"] for item in ranked[:3]] == [1, 0, 2]


def test_proengine_breaks_equal_rrf_scores_by_metadata_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _make_engine(
        monkeypatch,
        faiss_ids=[0],
        faiss_scores=[0.9],
        bm25_scores=[0.0, 1.0, 0.0],
        w_faiss=1.0,
        w_bm25=1.0,
        faiss_candidates=1,
        bm25_candidates=1,
    )

    result = engine.retrieve("RRF fusion ranking")

    assert [item["id"] for item in result.trace["fused_top"][:2]] == [0, 1]


def test_proengine_injects_runtime_verified_rrf_facts_into_system_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_prompt = rag_pro.base.SYSTEM_PROMPT
    try:
        engine = _make_engine(
            monkeypatch,
            faiss_ids=[0, 1, 2],
            faiss_scores=[0.9, 0.8, 0.7],
            bm25_scores=[1.0, 3.0, 2.0],
        )
        del engine
        assert "FAITS VÉRIFIÉS — FUSION RRF" in rag_pro.base.SYSTEM_PROMPT
        assert "k=20, w_faiss=1.0" in rag_pro.base.SYSTEM_PROMPT
    finally:
        rag_pro.base.SYSTEM_PROMPT = original_prompt
