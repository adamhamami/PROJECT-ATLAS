from __future__ import annotations

from tools.benchmark_atlas_generation import percentile_nearest_rank
from tools.evaluate_human_gold import format_gold_metrics_table


def test_gold_metrics_table_renders_ndcg_column_and_recall_depths():
    summary = {
        "answerable_only": {
            name: {
                "hit_at_7": 0.5,
                "mrr_at_7": 0.4,
                "precision_at_7": 0.3,
                "recall": 0.7,
            }
            for name in ("FAISS", "BM25", "RRF", "PRO")
        }
    }
    ndcg = {name: 0.6 for name in ("FAISS", "BM25", "RRF", "PRO")}
    lines = format_gold_metrics_table(summary, ndcg)

    assert "nDCG@7" in lines[0]
    assert "Recall@K" in lines[0]
    assert "No-answer Hit" not in lines[0]
    assert len(lines[2].split("|")) == len(lines[0].split("|"))
    assert "0.6000" in lines[2]


def test_nearest_rank_percentile_is_accurate_for_small_sample():
    values = [10.0, 20.0, 30.0, 40.0]
    assert percentile_nearest_rank(values, 0.50) == 20.0
    assert percentile_nearest_rank(values, 0.95) == 40.0


def test_faithfulness_worklist_preserves_exact_cited_evidence_without_auto_labels(tmp_path):
    from tools.create_faithfulness_review import build_review_rows

    report = {
        "generation_cases": [
            {
                "case_id": "rrf-case",
                "query": "Explain RRF.",
                "answer_for_human_review_redacted": (
                    "RRF combines ranked lists [S1]. A missing rank adds zero."
                ),
                "evidence_sources_for_human_review": [
                    {
                        "citation_id": "S1",
                        "chunk_id": "chunk-1",
                        "source": "docs/retrieval.md",
                        "content_excerpt_redacted": "Passage describing reciprocal rank fusion.",
                        "content_excerpt_sha256": "a" * 64,
                        "evidence_integrity": {"shown_excerpt_sha256": "a" * 64},
                    }
                ],
            }
        ]
    }
    rows = build_review_rows(report, tmp_path / "report.json")
    assert len(rows) == 2
    assert rows[0]["candidate_evidence"][0]["content_excerpt_redacted"].startswith("Passage")
    assert rows[0]["evidence_excerpt_hashes_verified"] is True
    assert rows[0]["human_review"]["judgment"] == "PENDING"
    assert rows[1]["cited_source_ids"] == []
    assert rows[1]["human_review"]["judgment"] == "PENDING"


def test_faithfulness_review_requires_human_rationale_and_records_provenance(tmp_path, monkeypatch):
    import builtins
    import json

    from tools.review_faithfulness import review

    review_file = tmp_path / "faithfulness.jsonl"
    review_file.write_text(
        json.dumps(
            {
                "review_id": "case-claim-001",
                "query": "Explain RRF",
                "claim_text": "RRF combines ranked lists.",
                "cited_source_ids": ["S1"],
                "candidate_evidence": [
                    {"citation_id": "S1", "content_excerpt_redacted": "RRF passage."}
                ],
                "evidence_excerpt_hashes_verified": True,
                "human_review": {
                    "judgment": "PENDING",
                    "rationale": "",
                    "reviewer_id": "",
                    "reviewed_at": None,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    answers = iter(["SUPPORTED", "The passage directly supports this statement."])
    monkeypatch.setattr(builtins, "input", lambda _prompt: next(answers))

    result = review(review_file, "reviewer-test")
    row = json.loads(review_file.read_text(encoding="utf-8").splitlines()[0])
    assert result["SUPPORTED"] == 1
    assert row["human_review"]["reviewer_id"] == "reviewer-test"
    assert row["human_review"]["rationale"]
    assert row["human_review"]["reviewed_at"]
    assert review_file.with_suffix(".review_summary.json").is_file()
