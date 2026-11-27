from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tools.build_gold_worklist import _write_exclusive, build


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_gold_worklist_resolves_candidates_without_modifying_original_template() -> None:
    root = Path(__file__).resolve().parents[2]
    template = (
        root
        / "vendor"
        / "hybrid_rag_source_normalized"
        / "reports"
        / "expert_audit_20261122_051100"
        / "gold_audited_TEMPLATE.jsonl"
    )
    metadata = root / "vendor/hybrid_rag_source_normalized/data/indexes/metadata.jsonl"
    before = _sha(template)
    worklist = build(template, metadata)
    after = _sha(template)
    assert before == after
    assert len(worklist) == 25
    assert sum(len(item["candidate_passages"]) for item in worklist) == 1000
    assert all(len(item["candidate_passages"]) == 40 for item in worklist)
    assert all(item["human_adjudication"]["status"] == "PENDING_HUMAN_REVIEW" for item in worklist)
    assert all(
        all(
            candidate["suggested_judgment"] in {"RELEVANT", "PARTIAL", "IRRELEVANT"}
            for candidate in item["candidate_passages"]
        )
        for item in worklist
    )
    assert all(
        all(
            row["judgment"] == "PENDING" and not row["rationale"]
            for row in item["human_adjudication"]["passage_judgments"]
        )
        for item in worklist
    )
    assert all(
        str(candidate["metadata_index"]) in {str(x) for x in item["candidate_metadata_indices"]}
        for item in worklist
        for candidate in item["candidate_passages"]
    )


def test_worklist_jsonl_is_valid_when_generated() -> None:
    root = Path(__file__).resolve().parents[2]
    path = root / "reports/gold_adjudication_worklist.jsonl"
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(rows) == 25


def test_worklist_writer_refuses_to_overwrite_existing_review(tmp_path: Path) -> None:
    target = tmp_path / "review.jsonl"
    target.write_text("review in progress", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _write_exclusive(target, "new review")
    assert target.read_text(encoding="utf-8") == "review in progress"
