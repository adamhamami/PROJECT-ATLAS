"""Validate human-adjudicated retrieval qrels and optionally run a real retrieval benchmark.

This tool deliberately refuses to run while any question or passage remains pending.
It never edits the source Gold template, metadata, FAISS index, or vendor scripts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKLIST = ROOT / "reports" / "gold_adjudication_worklist_v3_reviewed.jsonl"
DEFAULT_SOURCE = ROOT / "vendor" / "hybrid_rag_source_normalized"
DEFAULT_INDEX = DEFAULT_SOURCE / "data" / "indexes"
ALLOWED_JUDGMENTS = {"RELEVANT", "PARTIAL", "IRRELEVANT"}


class GoldValidationError(ValueError):
    """Human Gold is incomplete, malformed or internally inconsistent."""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise GoldValidationError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise GoldValidationError(f"Expected a JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_index(value: Any, question_id: str, field: str) -> str:
    if isinstance(value, bool):
        raise GoldValidationError(f"{question_id}: {field} contains a boolean index")
    text = str(value).strip()
    try:
        integer = int(text)
    except (TypeError, ValueError) as exc:
        raise GoldValidationError(
            f"{question_id}: invalid metadata index {value!r} in {field}"
        ) from exc
    if str(integer) != text or integer < 0:
        raise GoldValidationError(
            f"{question_id}: non-canonical metadata index {value!r} in {field}"
        )
    return str(integer)


def _validate_review_timestamp(value: Any, question_id: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise GoldValidationError(f"{question_id}: reviewed_at is required")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise GoldValidationError(f"{question_id}: reviewed_at must be ISO-8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise GoldValidationError(f"{question_id}: reviewed_at must include a timezone offset")


def validate_human_worklist(
    path: Path,
    *,
    expected_questions: int = 25,
    metadata_count: int | None = None,
) -> list[dict[str, Any]]:
    """Validate all question-level and passage-level human decisions before evaluation."""
    rows = read_jsonl(path)
    if len(rows) != expected_questions:
        raise GoldValidationError(f"Expected {expected_questions} questions, found {len(rows)}")

    seen_questions: set[str] = set()
    for position, row in enumerate(rows, 1):
        question_id = row.get("question_id")
        question = row.get("question")
        if not isinstance(question_id, str) or not question_id.strip():
            raise GoldValidationError(f"Invalid question_id at row {position}")
        if question_id in seen_questions:
            raise GoldValidationError(f"Duplicate question_id: {question_id}")
        seen_questions.add(question_id)
        if not isinstance(question, str) or not question.strip():
            raise GoldValidationError(f"{question_id}: question text is empty")

        audit = row.get("human_adjudication")
        if not isinstance(audit, dict):
            raise GoldValidationError(f"{question_id}: human_adjudication object is missing")
        status = audit.get("status")
        if status != "HUMAN_REVIEWED":
            raise GoldValidationError(
                f"{question_id}: review status is {status!r}, expected HUMAN_REVIEWED"
            )
        if not isinstance(audit.get("reviewer_id"), str) or not audit["reviewer_id"].strip():
            raise GoldValidationError(f"{question_id}: reviewer_id is required")
        if not isinstance(audit.get("reviewer_notes"), str) or not audit["reviewer_notes"].strip():
            raise GoldValidationError(f"{question_id}: reviewer_notes are required")
        _validate_review_timestamp(audit.get("reviewed_at"), question_id)

        answerable = audit.get("answerable")
        if not isinstance(answerable, bool):
            raise GoldValidationError(f"{question_id}: human answerable decision must be boolean")

        raw_candidates = row.get("candidate_metadata_indices")
        candidates = row.get("candidate_passages")
        judgments = audit.get("passage_judgments")
        if (
            not isinstance(raw_candidates, list)
            or not isinstance(candidates, list)
            or not isinstance(judgments, list)
        ):
            raise GoldValidationError(
                f"{question_id}: candidate and passage_judgment lists are required"
            )
        candidate_ids = [
            _canonical_index(x, question_id, "candidate_metadata_indices") for x in raw_candidates
        ]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise GoldValidationError(f"{question_id}: duplicate candidate metadata indices")
        candidate_content_ids: list[str] = []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                raise GoldValidationError(f"{question_id}: malformed candidate passage")
            candidate_id = _canonical_index(
                candidate.get("metadata_index"), question_id, "candidate_passages"
            )
            candidate_content_ids.append(candidate_id)
            content_hash = candidate.get("content_sha256")
            legacy_content = candidate.get("content")
            if content_hash is not None:
                if not isinstance(content_hash, str) or not re.fullmatch(
                    r"[0-9a-f]{64}", content_hash
                ):
                    raise GoldValidationError(
                        f"{question_id}: candidate {candidate_id} has an invalid content_sha256"
                    )
                if "content" in candidate:
                    raise GoldValidationError(
                        f"{question_id}: v3 candidate {candidate_id} must not "
                        "duplicate raw passage content"
                    )
            elif not isinstance(legacy_content, str) or not legacy_content.strip():
                raise GoldValidationError(
                    f"{question_id}: candidate {candidate_id} requires content_sha256"
                )
            if metadata_count is not None and int(candidate_id) >= metadata_count:
                raise GoldValidationError(
                    f"{question_id}: candidate {candidate_id} is outside metadata bounds"
                )
        if set(candidate_content_ids) != set(candidate_ids) or len(candidate_content_ids) != len(
            candidate_ids
        ):
            raise GoldValidationError(
                f"{question_id}: candidate index list does not match candidate passages"
            )

        normalized_judgments: dict[str, dict[str, Any]] = {}
        for item in judgments:
            if not isinstance(item, dict):
                raise GoldValidationError(f"{question_id}: malformed passage judgment")
            metadata_id = _canonical_index(
                item.get("metadata_index"), question_id, "passage_judgments"
            )
            if metadata_id in normalized_judgments:
                raise GoldValidationError(
                    f"{question_id}: duplicate judgment for passage {metadata_id}"
                )
            judgment = item.get("judgment")
            if judgment not in ALLOWED_JUDGMENTS:
                raise GoldValidationError(
                    f"{question_id}: passage {metadata_id} judgment must be "
                    "RELEVANT, PARTIAL or IRRELEVANT"
                )
            if not isinstance(item.get("rationale"), str) or not item["rationale"].strip():
                raise GoldValidationError(
                    f"{question_id}: passage {metadata_id} requires a human rationale"
                )
            normalized_judgments[metadata_id] = item
        if set(normalized_judgments) != set(candidate_ids):
            raise GoldValidationError(
                f"{question_id}: every candidate must have exactly one human judgment"
            )

        additional = audit.get("additional_relevant_passages", [])
        if not isinstance(additional, list):
            raise GoldValidationError(f"{question_id}: additional_relevant_passages must be a list")
        additional_ids: set[str] = set()
        for item in additional:
            if not isinstance(item, dict):
                raise GoldValidationError(f"{question_id}: malformed additional relevant passage")
            metadata_id = _canonical_index(
                item.get("metadata_index"), question_id, "additional_relevant_passages"
            )
            if metadata_id in additional_ids or metadata_id in candidate_ids:
                raise GoldValidationError(
                    f"{question_id}: duplicate additional passage {metadata_id}"
                )
            additional_ids.add(metadata_id)
            if item.get("judgment") != "RELEVANT":
                raise GoldValidationError(
                    f"{question_id}: additional passages must be explicitly RELEVANT"
                )
            if not isinstance(item.get("rationale"), str) or not item["rationale"].strip():
                raise GoldValidationError(
                    f"{question_id}: additional passage {metadata_id} requires a rationale"
                )
            if not isinstance(item.get("chunk_id"), str) or not item["chunk_id"].strip():
                raise GoldValidationError(
                    f"{question_id}: additional passage {metadata_id} requires "
                    "its metadata chunk_id"
                )
            content_hash = item.get("content_sha256")
            if not isinstance(content_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", content_hash):
                raise GoldValidationError(
                    f"{question_id}: additional passage {metadata_id} requires "
                    "a valid content_sha256"
                )
            if metadata_count is not None and int(metadata_id) >= metadata_count:
                raise GoldValidationError(
                    f"{question_id}: additional passage {metadata_id} is outside metadata bounds"
                )

        human_relevant = {
            index for index, item in normalized_judgments.items() if item["judgment"] == "RELEVANT"
        } | additional_ids
        declared_relevant_raw = audit.get("relevant_metadata_indices")
        if not isinstance(declared_relevant_raw, list):
            raise GoldValidationError(f"{question_id}: relevant_metadata_indices must be a list")
        declared_relevant = {
            _canonical_index(x, question_id, "relevant_metadata_indices")
            for x in declared_relevant_raw
        }
        if len(declared_relevant) != len(declared_relevant_raw):
            raise GoldValidationError(f"{question_id}: duplicate relevant metadata indices")
        if declared_relevant != human_relevant:
            raise GoldValidationError(
                f"{question_id}: relevant_metadata_indices must exactly match "
                "passage-level RELEVANT judgments"
            )
        if answerable and not human_relevant:
            raise GoldValidationError(
                f"{question_id}: answerable=True requires at least one RELEVANT passage"
            )
        if not answerable and human_relevant:
            raise GoldValidationError(
                f"{question_id}: answerable=False cannot have RELEVANT passages"
            )

        grade_by_id = {
            metadata_id: {"RELEVANT": 2, "PARTIAL": 1, "IRRELEVANT": 0}[item["judgment"]]
            for metadata_id, item in normalized_judgments.items()
        }
        for metadata_id in additional_ids:
            grade_by_id[metadata_id] = 2
        row["_relevant_ids_int"] = sorted(int(value) for value in human_relevant)
        row["_answerable"] = answerable
        row["_grades"] = {str(index): grade for index, grade in grade_by_id.items()}
        row["_judged_ids"] = sorted(grade_by_id)

    return rows


def _line_count(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig") as stream:
        return sum(1 for line in stream if line.strip())


def graded_ndcg_at_k(ranking: list[str], grades: dict[str, int], k: int = 7) -> float:
    """Compute gain-based nDCG with REL=2, PARTIAL=1, IRRELEVANT=0."""
    import math

    if k < 1:
        raise ValueError("k must be positive")
    actual = ranking[:k]
    dcg = sum(
        (2 ** grades.get(str(item), 0) - 1) / math.log2(rank + 1)
        for rank, item in enumerate(actual, 1)
    )
    ideal_grades = sorted(grades.values(), reverse=True)[:k]
    idcg = sum((2**grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(ideal_grades, 1))
    return float(dcg / idcg) if idcg else 0.0


def require_judged_coverage(
    question_id: str, method: str, ranking: list[str], judged_ids: set[str], depth: int
) -> None:
    """Fail closed when a retrieved result has no human judgment at evaluation depth."""
    unjudged = [str(item) for item in ranking[:depth] if str(item) not in judged_ids]
    if unjudged:
        sample = ", ".join(unjudged[:10])
        raise GoldValidationError(
            f"{question_id}/{method}: {len(unjudged)} unjudged passages occur within top-{depth} "
            f"({sample}). Expand and adjudicate the candidate pool before computing metrics; "
            "unjudged passages must never be treated as irrelevant."
        )


def format_gold_metrics_table(
    summary: dict[str, Any],
    graded_ndcg_summary: dict[str, float | None],
) -> list[str]:
    """Render retrieval metrics for answerable questions only."""
    lines = [
        "| Method | Hit@7 | MRR@7 | Precision@7 | Recall@K | nDCG@7 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    answerable = summary["answerable_only"]
    for method in ("FAISS", "BM25", "RRF", "PRO"):
        value = answerable[method]
        ndcg = graded_ndcg_summary.get(method)
        ndcg_text = f"{ndcg:.4f}" if ndcg is not None else "N/A"
        recall_text = f"{value['recall']:.4f}" if value.get("recall") is not None else "N/A"
        lines.append(
            f"| {method} | {value['hit_at_7']:.4f} | {value['mrr_at_7']:.4f} | "
            f"{value['precision_at_7']:.4f} | {recall_text} | {ndcg_text} |"
        )
    return lines


def run_retrieval_benchmark(
    validated_rows: list[dict[str, Any]],
    *,
    worklist_path: Path,
    source_root: Path,
    index_dir: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Run the immutable upstream ProEngine against validated human qrels."""
    scripts_dir = source_root / "scripts"
    for name in ("rag_assistant.py", "rag_pro.py", "project_paths.py", "memory_manager.py"):
        if not (scripts_dir / name).is_file():
            raise FileNotFoundError(f"Missing Hybrid RAG runtime script: {scripts_dir / name}")
    sys.path.insert(0, str(scripts_dir.resolve()))
    sys.path.insert(0, str((source_root / "tools").resolve()))
    import hybrid_eval as upstream_eval
    import rag_assistant as base
    import rag_pro as pro

    # Redirect mutable runtime state, but keep index and metadata read-only inputs.
    runtime_root = ROOT / "data" / "rag_runtime_evaluation"
    runtime_root.mkdir(parents=True, exist_ok=True)
    base.ROOT_DIR = source_root
    base.INDEX_DIR = index_dir
    base.INDEX_PATH = index_dir / "knowledge_base.faiss"
    base.METADATA_PATH = index_dir / "metadata.jsonl"
    base.LOG_DIR = runtime_root / "logs"
    base.LOG_DIR.mkdir(parents=True, exist_ok=True)
    base.INTERACTIONS_PATH = base.LOG_DIR / "interactions.jsonl"
    base.FEEDBACK_PATH = base.LOG_DIR / "feedback.jsonl"
    base.ERROR_LOG_PATH = base.LOG_DIR / "assistant.log"

    metadata = base.load_metadata()
    index = base.load_vector_index()
    if len(metadata) != index.ntotal:
        raise RuntimeError(
            f"FAISS/metadata mismatch: {index.ntotal} vectors vs {len(metadata)} metadata rows"
        )

    # Bind every adjudicated judgment to the exact immutable metadata row that
    # will be evaluated. This prevents editing passage text in the worklist
    # without changing the underlying corpus row referenced by its ID.
    for row in validated_rows:
        question_id = row["question_id"]
        passage_by_id = {str(item["metadata_index"]): item for item in row["candidate_passages"]}
        for metadata_id, item in passage_by_id.items():
            source_row = metadata[int(metadata_id)]
            if item.get("chunk_id") != source_row.get("chunk_id"):
                raise GoldValidationError(
                    f"{question_id}: candidate {metadata_id} chunk_id no longer "
                    "matches immutable metadata"
                )
            expected_content_hash = item.get("content_sha256")
            if expected_content_hash is not None:
                actual_content_hash = hashlib.sha256(
                    str(source_row.get("content", "")).encode("utf-8")
                ).hexdigest()
                if actual_content_hash != expected_content_hash:
                    raise GoldValidationError(
                        f"{question_id}: candidate {metadata_id} content hash does not "
                        "match immutable metadata"
                    )
            elif item.get("content") != source_row.get("content"):
                raise GoldValidationError(
                    f"{question_id}: legacy candidate {metadata_id} no longer "
                    "matches immutable metadata"
                )
        for item in row["human_adjudication"].get("additional_relevant_passages", []):
            source_row = metadata[int(item["metadata_index"])]
            if item.get("chunk_id") != source_row.get("chunk_id"):
                raise GoldValidationError(
                    f"{question_id}: additional passage {item['metadata_index']} "
                    "chunk_id does not match metadata"
                )
            actual_content_hash = hashlib.sha256(
                str(source_row.get("content", "")).encode("utf-8")
            ).hexdigest()
            if item.get("content_sha256") != actual_content_hash:
                raise GoldValidationError(
                    f"{question_id}: additional passage {item['metadata_index']} "
                    "content hash does not match metadata"
                )

    config = pro.ProConfig(
        faiss_candidates=60,
        bm25_candidates=60,
        rrf_k=20,
        w_faiss=1.0,
        w_bm25=2.0,
        top_k=7,
        glossary=True,
        tokenizer_v2=False,
        project_kb=False,
        rerank_model=None,
        trace_fused_top=120,
    )
    engine = pro.ProEngine(index, metadata, config)
    min_chars = getattr(base, "MIN_CONTENT_CHARS", 50)
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    rankings_by_method: dict[str, dict[str, list[str]]] = {
        name: {} for name in ("FAISS", "BM25", "RRF", "PRO")
    }
    qrels: dict[str, list[str]] = {}

    for row in validated_rows:
        question_id = row["question_id"]
        retrieval_started = time.perf_counter()
        retrieval = engine.retrieve(row["question"])
        latency_ms = (time.perf_counter() - retrieval_started) * 1000
        latencies.append(latency_ms)
        trace = retrieval.trace
        upstream_eval.validate_trace(trace, config.trace_fused_top)
        ranked = {
            "FAISS": upstream_eval.extract_ranked_ids(trace["faiss"], metadata, min_chars),
            "BM25": upstream_eval.extract_ranked_ids(trace["bm25"], metadata, min_chars),
            "RRF": upstream_eval.extract_ranked_ids(trace["fused_top"], metadata, min_chars),
            "PRO": upstream_eval.extract_ranked_ids(trace["selected"], metadata, min_chars),
        }
        if len(retrieval.documents) != len(trace["selected"]):
            raise RuntimeError(f"{question_id}: selected trace and returned documents differ")
        relevant_ids = set(row["_relevant_ids_int"])
        judged_ids = set(row["_judged_ids"])
        grades = dict(row["_grades"])
        qrels[question_id] = [str(value) for value in sorted(relevant_ids)]
        methods: dict[str, Any] = {}
        for method, ranking in ranked.items():
            recall_k = 7 if method == "PRO" else 60
            require_judged_coverage(question_id, method, ranking, judged_ids, recall_k)
            metrics = upstream_eval.calculate_metrics(ranking, relevant_ids, recall_k=recall_k)
            metrics["ndcg_at_7"] = graded_ndcg_at_k(ranking, grades, k=7)
            metrics["judged_coverage_at_recall_k"] = 1.0
            methods[method] = metrics
            rankings_by_method[method][question_id] = [str(value) for value in ranking]
        results.append(
            {
                "id": question_id,
                "question": row["question"],
                "answerable": row["_answerable"],
                "relevant_count": len(relevant_ids),
                "relevant_ids": sorted(relevant_ids),
                "latency_ms": round(latency_ms, 3),
                "methods": methods,
                "retrieved_ids": ranked,
            }
        )

    elapsed = time.perf_counter() - started
    summary = upstream_eval.build_summary(results)
    answerable_results = [row for row in results if row["answerable"]]
    graded_ndcg_summary = {
        method: (
            statistics.mean(row["methods"][method]["ndcg_at_7"] for row in answerable_results)
            if answerable_results
            else None
        )
        for method in ("FAISS", "BM25", "RRF", "PRO")
    }
    no_answer_rows = [row for row in results if not row["answerable"]]

    report = {
        "schema_version": "1.0",
        "benchmark_type": "HUMAN_ADJUDICATED_RETRIEVAL",
        "created_at": datetime.now(UTC).isoformat(),
        "relevance_source": "Human adjudication in versioned Atlas worklist",
        "regex_relevance_used": False,
        "gold_source": str(worklist_path.resolve()),
        "gold_sha256": sha256_file(worklist_path),
        "metadata_sha256": sha256_file(index_dir / "metadata.jsonl"),
        "faiss_sha256": sha256_file(index_dir / "knowledge_base.faiss"),
        "knowledge_base": {"chunks": len(metadata), "vectors": index.ntotal, "dimension": index.d},
        "configuration": {
            "faiss_candidates": config.faiss_candidates,
            "bm25_candidates": config.bm25_candidates,
            "rrf_k": config.rrf_k,
            "w_faiss": config.w_faiss,
            "w_bm25": config.w_bm25,
            "top_k": config.top_k,
            "glossary": config.glossary,
            "tokenizer_v2": config.tokenizer_v2,
            "project_kb": config.project_kb,
            "reranker": config.rerank_model,
            "trace_fused_top": config.trace_fused_top,
        },
        "latency": {
            "question_count": len(latencies),
            "mean_ms": statistics.mean(latencies) if latencies else None,
            "median_ms": statistics.median(latencies) if latencies else None,
            "max_ms": max(latencies) if latencies else None,
            "total_seconds": round(elapsed, 3),
        },
        "summary": summary,
        "graded_ndcg_at_7_answerable_only": graded_ndcg_summary,
        "judgment_coverage_policy": {
            "status": "STRICT_TOP_K_COVERAGE_REQUIRED",
            "note": (
                "Any unjudged item in an evaluated ranking depth blocks the benchmark; "
                "unjudged is never assumed irrelevant."
            ),
        },
        "unanswerable_question_count": len(no_answer_rows),
        "unanswerable_abstention_quality": {
            "status": "NOT_MEASURED_IN_RETRIEVAL_ONLY_BENCHMARK",
            "note": (
                "Abstention correctness requires answer-generation evaluation; "
                "it is not inferred from retrieval hit metrics."
            ),
        },
        "results": results,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    json_path = output_dir / "human_gold_retrieval.json"
    markdown_path = output_dir / "human_gold_retrieval.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Human-adjudicated retrieval benchmark",
        "",
        f"- Questions: {len(results)}",
        f"- Answerable: {sum(row['answerable'] for row in results)}",
        f"- Unanswerable: {len(no_answer_rows)}",
        f"- Mean retrieval latency: {report['latency']['mean_ms']:.2f} ms",
        "- Reranker: disabled",
        "- ProjectKB: disabled",
        "- LLM generation: not run (retrieval-only benchmark)",
        "- nDCG uses graded labels: RELEVANT=2, PARTIAL=1, IRRELEVANT=0.",
        "- Recall depth: FAISS/BM25/RRF@60 and PRO@7.",
        "",
    ]
    lines.extend(format_gold_metrics_table(summary, graded_ndcg_summary))
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- Worklist SHA-256: `{report['gold_sha256']}`",
            f"- Metadata SHA-256: `{report['metadata_sha256']}`",
            f"- FAISS SHA-256: `{report['faiss_sha256']}`",
            "",
        ]
    )
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, markdown_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worklist", type=Path, default=DEFAULT_WORKLIST)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_INDEX / "metadata.jsonl")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--expected-questions", type=int, default=25)
    parser.add_argument(
        "--run-retrieval",
        action="store_true",
        help="Run live FAISS/BM25/RRF/PRO only after Gold validation",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    metadata_count = _line_count(args.metadata)
    validated = validate_human_worklist(
        args.worklist, expected_questions=args.expected_questions, metadata_count=metadata_count
    )
    answerable_count = sum(row["_answerable"] for row in validated)
    relevant_count = sum(len(row["_relevant_ids_int"]) for row in validated)
    print(
        f"HUMAN GOLD VALIDATION PASSED: {len(validated)} questions, "
        f"{answerable_count} answerable, {len(validated) - answerable_count} unanswerable, "
        f"{relevant_count} relevant passages."
    )
    if args.run_retrieval:
        output_dir = args.output_dir or (
            ROOT / "reports" / f"human_adjudicated_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        paths = run_retrieval_benchmark(
            validated,
            worklist_path=args.worklist.resolve(),
            source_root=args.source_root.resolve(),
            index_dir=args.index_dir.resolve(),
            output_dir=output_dir,
        )
        print(f"JSON report: {paths[0]}")
        print(f"Markdown report: {paths[1]}")
    else:
        print("Retrieval was not run. Pass --run-retrieval after reviewing the validation summary.")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        raise SystemExit(main())
    except GoldValidationError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
