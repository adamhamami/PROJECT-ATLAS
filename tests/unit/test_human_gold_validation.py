from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.evaluate_human_gold import GoldValidationError, validate_human_worklist


def _write_worklist(path: Path, *, reviewed: bool) -> None:
    rows = []
    for question_id, candidate_ids in (("C01", ["10", "11"]), ("C02", ["12"])):
        passage_judgments = []
        relevant = []
        candidates = []
        for metadata_id in candidate_ids:
            judgment = "RELEVANT" if metadata_id == "10" else "IRRELEVANT"
            if judgment == "RELEVANT":
                relevant.append(metadata_id)
            passage_judgments.append(
                {
                    "metadata_index": metadata_id,
                    "judgment": judgment if reviewed else "PENDING",
                    "rationale": "Direct support." if reviewed else "",
                }
            )
            candidates.append({"metadata_index": metadata_id, "content": f"passage {metadata_id}"})
        rows.append(
            {
                "question_id": question_id,
                "question": f"Question {question_id}",
                "candidate_metadata_indices": candidate_ids,
                "candidate_passages": candidates,
                "human_adjudication": {
                    "status": "HUMAN_REVIEWED" if reviewed else "PENDING_HUMAN_REVIEW",
                    "reviewer_id": "reviewer-1" if reviewed else "",
                    "reviewer_notes": "Reviewed the evidence." if reviewed else "",
                    "reviewed_at": "2026-11-23T10:00:00+01:00" if reviewed else None,
                    "answerable": bool(relevant) if reviewed else None,
                    "relevant_metadata_indices": relevant if reviewed else [],
                    "passage_judgments": passage_judgments,
                    "additional_relevant_passages": [],
                },
            }
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_human_gold_gate_rejects_pending_worklist(tmp_path: Path) -> None:
    path = tmp_path / "worklist.jsonl"
    _write_worklist(path, reviewed=False)
    with pytest.raises(GoldValidationError, match="PENDING_HUMAN_REVIEW"):
        validate_human_worklist(path, expected_questions=2, metadata_count=20)


def test_human_gold_accepts_complete_reviewed_worklist(tmp_path: Path) -> None:
    path = tmp_path / "worklist.jsonl"
    _write_worklist(path, reviewed=True)
    rows = validate_human_worklist(path, expected_questions=2, metadata_count=20)
    assert len(rows) == 2
    assert rows[0]["_relevant_ids_int"] == [10]
    assert rows[1]["_relevant_ids_int"] == []
    assert rows[1]["_answerable"] is False


def test_human_gold_rejects_relevance_list_that_disagrees_with_passage_judgments(
    tmp_path: Path,
) -> None:
    path = tmp_path / "worklist.jsonl"
    _write_worklist(path, reviewed=True)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["human_adjudication"]["relevant_metadata_indices"] = ["11"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(GoldValidationError, match="exactly match passage-level"):
        validate_human_worklist(path, expected_questions=2, metadata_count=20)


def test_human_gold_requires_timezone_aware_review_timestamp(tmp_path: Path) -> None:
    path = tmp_path / "worklist.jsonl"
    _write_worklist(path, reviewed=True)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["human_adjudication"]["reviewed_at"] = "2026-11-23T10:00:00"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(GoldValidationError, match="timezone offset"):
        validate_human_worklist(path, expected_questions=2, metadata_count=20)


def test_graded_ndcg_respects_partial_relevance_and_rank_order():
    from tools.evaluate_human_gold import graded_ndcg_at_k

    grades = {"strong": 2, "partial": 1, "irrelevant": 0}
    ideal = graded_ndcg_at_k(["strong", "partial", "irrelevant"], grades, k=3)
    reversed_order = graded_ndcg_at_k(["irrelevant", "partial", "strong"], grades, k=3)
    assert ideal == pytest.approx(1.0)
    assert reversed_order < ideal


def test_gold_evaluation_fails_closed_on_unjudged_top_k_passages():
    from tools.evaluate_human_gold import GoldValidationError, require_judged_coverage

    with pytest.raises(GoldValidationError, match="unjudged passages"):
        require_judged_coverage("C01", "FAISS", ["1", "2", "999"], {"1", "2"}, 3)


def test_v3_worklist_requires_hash_and_rejects_copied_plaintext(tmp_path: Path) -> None:
    path = tmp_path / "gold_v3.jsonl"
    _write_worklist(path, reviewed=True)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    import hashlib

    for row in rows:
        for candidate in row["candidate_passages"]:
            content = candidate.pop("content")
            candidate["content_sha256"] = hashlib.sha256(content.encode("utf-8")).hexdigest()
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    validated = validate_human_worklist(path, expected_questions=2, metadata_count=20)
    assert len(validated) == 2

    rows[0]["candidate_passages"][0]["content"] = "copied raw passage"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(GoldValidationError, match="must not duplicate raw passage content"):
        validate_human_worklist(path, expected_questions=2, metadata_count=20)


def test_human_gold_requires_hash_for_additional_relevant_passages(tmp_path: Path) -> None:
    import hashlib

    path = tmp_path / "gold_v3.jsonl"
    _write_worklist(path, reviewed=True)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    row = rows[0]
    row["human_adjudication"]["additional_relevant_passages"] = [
        {
            "metadata_index": "15",
            "chunk_id": "chunk-15",
            "judgment": "RELEVANT",
            "rationale": "Directly supports the answer.",
            "content_sha256": hashlib.sha256(b"extra passage").hexdigest(),
        }
    ]
    row["human_adjudication"]["relevant_metadata_indices"].append("15")
    path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
    validated = validate_human_worklist(path, expected_questions=2, metadata_count=20)
    assert "15" in validated[0]["_grades"]

    rows[0]["human_adjudication"]["additional_relevant_passages"][0].pop("content_sha256")
    path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
    with pytest.raises(GoldValidationError, match="requires a valid content_sha256"):
        validate_human_worklist(path, expected_questions=2, metadata_count=20)


def test_ai_triage_never_satisfies_human_gold_gate(tmp_path: Path) -> None:
    pending = tmp_path / "pending.jsonl"
    _write_worklist(pending, reviewed=False)
    rows = [json.loads(line) for line in pending.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["ai_triage"] = {
            "status": "AI_ADVISORY_NOT_HUMAN",
            "passages": [
                {
                    "metadata_index": item["metadata_index"],
                    "suggested_judgment": "RELEVANT",
                    "confidence": 0.99,
                    "rationale": "AI says relevant.",
                }
                for item in row["candidate_passages"]
            ],
        }
    pending.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(GoldValidationError, match="PENDING_HUMAN_REVIEW"):
        validate_human_worklist(pending, expected_questions=2, metadata_count=20)

    reviewed = tmp_path / "reviewed.jsonl"
    _write_worklist(reviewed, reviewed=True)
    rows = [json.loads(line) for line in reviewed.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["ai_triage"] = {"status": "AI_ADVISORY_NOT_HUMAN", "passages": []}
    reviewed.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    validated = validate_human_worklist(reviewed, expected_questions=2, metadata_count=20)
    assert len(validated) == 2


def test_frozen_metrics_use_only_human_reviewed_ranks(tmp_path: Path) -> None:
    from tools.compute_frozen_gold_metrics import compute_metrics_from_worklist

    path = tmp_path / "ranked_reviewed.jsonl"
    rows = []
    for question_id, candidates in (("C01", ["10", "11", "12"]), ("C02", ["13", "14"])):
        passages = []
        judgments = []
        for metadata_id in candidates:
            rank = int(metadata_id) - 9 if question_id == "C01" else int(metadata_id) - 12
            passages.append(
                {
                    "metadata_index": metadata_id,
                    "content_sha256": "a" * 64,
                    "candidate_ranks": {
                        "faiss": rank,
                        "bm25": rank,
                        "rrf": rank,
                        "pro": rank,
                    },
                }
            )
            judgments.append(
                {
                    "metadata_index": metadata_id,
                    "judgment": "RELEVANT" if metadata_id == "10" else "IRRELEVANT",
                    "rationale": "Human rationale.",
                }
            )
        relevant = ["10"] if question_id == "C01" else []
        rows.append(
            {
                "question_id": question_id,
                "question": f"Question {question_id}",
                "candidate_metadata_indices": candidates,
                "candidate_passages": passages,
                "human_adjudication": {
                    "status": "HUMAN_REVIEWED",
                    "reviewer_id": "reviewer-1",
                    "reviewer_notes": "Reviewed by a human.",
                    "reviewed_at": "2026-11-27T10:00:00+00:00",
                    "answerable": bool(relevant),
                    "relevant_metadata_indices": relevant,
                    "passage_judgments": judgments,
                    "additional_relevant_passages": [],
                },
            }
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    summary = compute_metrics_from_worklist(path, expected_questions=2, k=7)
    assert summary["answerable_question_count"] == 1
    assert summary["methods"]["PRO"]["hit_at_7"] == 1.0
    assert summary["methods"]["PRO"]["mrr_at_7"] == 1.0
    assert summary["methods"]["PRO"]["ndcg_at_7"] == pytest.approx(1.0)
    assert summary["ai_triage_used"] is False
