"""Compute frozen Hit@7, MRR@7 and nDCG@7 from a human-reviewed Gold worklist.

No labels are assigned here and no retrieval is run. Ranks are read from the
frozen V3 candidate pool, so later tuning cannot change the reported result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.evaluate_human_gold import (  # noqa: E402
    GoldValidationError,
    format_gold_metrics_table,
    graded_ndcg_at_k,
    require_judged_coverage,
    sha256_file,
    validate_human_worklist,
)

RANK_KEYS = {"FAISS": "faiss", "BM25": "bm25", "RRF": "rrf", "PRO": "pro"}


def compute_metrics_from_worklist(
    path: Path,
    *,
    expected_questions: int = 25,
    k: int = 7,
    metadata_count: int | None = None,
) -> dict[str, Any]:
    """Return answerable-only metrics after the strict human-gate validation."""
    if k < 1:
        raise ValueError("k must be positive")
    rows = validate_human_worklist(
        path, expected_questions=expected_questions, metadata_count=metadata_count
    )
    totals = {
        method: {"hit": 0.0, "mrr": 0.0, "ndcg": 0.0, "precision": 0.0} for method in RANK_KEYS
    }
    answerable = 0

    for row in rows:
        if not row["_answerable"]:
            continue
        answerable += 1
        question_id = str(row["question_id"])
        relevant = {str(value) for value in row["_relevant_ids_int"]}
        judged_ids = {str(value) for value in row["_judged_ids"]}
        grades = {str(key): int(value) for key, value in row["_grades"].items()}
        passages = {
            str(item.get("metadata_index")): item
            for item in row.get("candidate_passages", [])
            if isinstance(item, dict)
        }
        for method, rank_key in RANK_KEYS.items():
            ranked: list[tuple[int, int, str]] = []
            for metadata_id, passage in passages.items():
                ranks = passage.get("candidate_ranks")
                rank = ranks.get(rank_key) if isinstance(ranks, dict) else None
                if isinstance(rank, int) and not isinstance(rank, bool) and rank > 0:
                    ranked.append((rank, int(metadata_id), metadata_id))
            ranked.sort(key=lambda item: (item[0], item[1]))
            ranking = [metadata_id for _, _, metadata_id in ranked][:k]
            require_judged_coverage(question_id, method, ranking, judged_ids, k)
            hits = [metadata_id for metadata_id in ranking if metadata_id in relevant]
            totals[method]["hit"] += float(bool(hits))
            totals[method]["mrr"] += 1.0 / (ranking.index(hits[0]) + 1) if hits else 0.0
            totals[method]["ndcg"] += graded_ndcg_at_k(ranking, grades, k=k)
            totals[method]["precision"] += len(hits) / k

    if answerable == 0:
        raise GoldValidationError(
            "No answerable question was human-reviewed; metrics are undefined"
        )

    answerable_only: dict[str, dict[str, float | None]] = {}
    ndcg_summary: dict[str, float] = {}
    for method in RANK_KEYS:
        values = {
            "hit_at_7": totals[method]["hit"] / answerable,
            "mrr_at_7": totals[method]["mrr"] / answerable,
            "precision_at_7": totals[method]["precision"] / answerable,
            "ndcg_at_7": totals[method]["ndcg"] / answerable,
        }
        answerable_only[method] = {**values, "recall": None}
        ndcg_summary[method] = values["ndcg_at_7"]

    return {
        "status": "COMPUTED_FROM_HUMAN_REVIEWED_WORKLIST",
        "source": "frozen_v3_candidate_ranks",
        "labels_authority": "human_adjudication.only",
        "ai_triage_used": False,
        "k": k,
        "question_count": len(rows),
        "answerable_question_count": answerable,
        "unanswerable_question_count": len(rows) - answerable,
        "answerable_only": answerable_only,
        "ndcg_summary": ndcg_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--worklist",
        type=Path,
        default=ROOT / "reports" / "gold_adjudication_worklist_v3_reviewed.jsonl",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=(
            ROOT / "vendor" / "hybrid_rag_source_normalized" / "data" / "indexes" / "metadata.jsonl"
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "gold_v3_metrics")
    parser.add_argument("--expected-questions", type=int, default=25)
    parser.add_argument("--k", type=int, default=7)
    args = parser.parse_args(argv)

    worklist = args.worklist.resolve()
    metadata_count = None
    if args.metadata.is_file():
        with args.metadata.open("r", encoding="utf-8-sig") as stream:
            metadata_count = sum(1 for line in stream if line.strip())

    summary = compute_metrics_from_worklist(
        worklist,
        expected_questions=args.expected_questions,
        k=args.k,
        metadata_count=metadata_count,
    )
    summary["worklist_sha256"] = sha256_file(worklist)
    summary["metadata_sha256"] = (
        sha256_file(args.metadata.resolve()) if args.metadata.is_file() else None
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "metrics.json"
    md_path = args.output_dir / "metrics.md"
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    table = "\n".join(format_gold_metrics_table(summary, summary["ndcg_summary"]))
    md_path.write_text(
        "# Gold V3 metrics\n\n"
        f"Status: `{summary['status']}`\n\n"
        f"Answerable questions: {summary['answerable_question_count']}\n\n"
        f"{table}\n\n"
        "No metric is valid unless the human Gold gate passed.\n",
        encoding="utf-8",
    )
    print(f"Metrics: {md_path}")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
