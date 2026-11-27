"""Build an expanded, unjudged human-review pool from the current hybrid retriever.

This tool does not assign relevance labels. It pools top-60 FAISS and BM25
candidates plus the RRF union so the later evaluator can demand complete
human-judgment coverage at Recall@60.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE = (
    ROOT
    / "vendor"
    / "hybrid_rag_source_normalized"
    / "reports"
    / "expert_audit_20261122_051100"
    / "gold_audited_TEMPLATE.jsonl"
)
DEFAULT_SOURCE = ROOT / "vendor" / "hybrid_rag_source_normalized"
DEFAULT_INDEX = DEFAULT_SOURCE / "data" / "indexes"
DEFAULT_OUTPUT = ROOT / "reports" / "gold_adjudication_worklist_v3.jsonl"
DEFAULT_SUMMARY = ROOT / "reports" / "gold_adjudication_summary_v3.md"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def build_pool(
    template_path: Path,
    source_root: Path,
    index_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    scripts_dir = source_root / "scripts"
    required = ("rag_assistant.py", "rag_pro.py", "project_paths.py", "memory_manager.py")
    missing = [name for name in required if not (scripts_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Hybrid RAG scripts: {missing}")
    sys.path.insert(0, str(scripts_dir.resolve()))
    sys.path.insert(0, str((source_root / "tools").resolve()))
    import rag_assistant as base
    import rag_pro as pro

    runtime_root = ROOT / "data" / "rag_runtime_gold_pool"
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
    base.validate_knowledge_base(index, metadata)
    if len(metadata) != int(index.ntotal):
        raise RuntimeError("FAISS and metadata counts differ")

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
    templates = read_jsonl(template_path)
    if len(templates) != 25:
        raise ValueError(f"Expected 25 Gold template questions, found {len(templates)}")

    rows: list[dict[str, Any]] = []
    for question in templates:
        question_id = str(question["id"])
        retrieval = engine.retrieve(str(question["question"]))
        trace = retrieval.trace
        fused_rows = list(trace.get("fused_top", []))
        if len(fused_rows) != int(trace.get("fused_size", len(fused_rows))):
            raise RuntimeError(
                f"{question_id}: RRF trace incomplete; increase trace_fused_top before pooling"
            )
        ranks: dict[int, dict[str, int]] = defaultdict(dict)
        for method, records in (
            ("faiss", trace.get("faiss", [])),
            ("bm25", trace.get("bm25", [])),
        ):
            for record in records:
                if record.get("id") is not None:
                    ranks[int(record["id"])][method] = int(record.get("rank", 0))
        for rank, record in enumerate(fused_rows, 1):
            if record.get("id") is not None:
                ranks[int(record["id"])]["rrf"] = rank
        for rank, raw_id in enumerate(trace.get("selected", []), 1):
            ranks[int(raw_id)]["pro"] = rank

        candidate_indices = sorted(
            ranks,
            key=lambda metadata_index: (
                min((rank for rank in ranks[metadata_index].values() if rank > 0), default=10**9),
                metadata_index,
            ),
        )
        passages: list[dict[str, Any]] = []
        for candidate_rank, metadata_index in enumerate(candidate_indices, 1):
            source = metadata[metadata_index]
            content = source.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            passages.append(
                {
                    "metadata_index": str(metadata_index),
                    "candidate_rank": candidate_rank,
                    "candidate_ranks": ranks[metadata_index],
                    "chunk_id": source.get("chunk_id"),
                    "repository": source.get("repository"),
                    "relative_path": source.get("relative_path"),
                    "language": source.get("language"),
                    "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                    "content_chars": len(content),
                    "suggested_judgment": "UNASSESSED",
                    "suggested_rationale": "",
                }
            )

        rows.append(
            {
                "schema_version": "3.0",
                "question_id": question_id,
                "question_type": question.get("type"),
                "question": question["question"],
                "answerable_hypothesis": question.get("answerable"),
                "candidate_source": "live_top60_faiss_bm25_plus_rrf_union",
                "pooling_depth": {"faiss": 60, "bm25": 60, "rrf_union": len(fused_rows)},
                "candidate_metadata_indices": [item["metadata_index"] for item in passages],
                "candidate_passages": passages,
                "human_adjudication": {
                    "answerable": None,
                    "relevant_metadata_indices": [],
                    "reviewer_notes": "",
                    "reviewer_id": "",
                    "reviewed_at": None,
                    "additional_relevant_passages": [],
                    "passage_judgments": [
                        {
                            "metadata_index": item["metadata_index"],
                            "judgment": "PENDING",
                            "rationale": "",
                        }
                        for item in passages
                    ],
                    "status": "PENDING_HUMAN_REVIEW",
                },
            }
        )

    manifest = {
        "schema_version": "1.0",
        "created_at": datetime.now(UTC).isoformat(),
        "template_path": str(template_path.resolve()),
        "template_sha256": sha256_file(template_path),
        "source_root": str(source_root.resolve()),
        "metadata_sha256": sha256_file(index_dir / "metadata.jsonl"),
        "faiss_sha256": sha256_file(index_dir / "knowledge_base.faiss"),
        "faiss_vectors": int(index.ntotal),
        "faiss_dimension": int(index.d),
        "configuration": {
            "faiss_candidates": config.faiss_candidates,
            "bm25_candidates": config.bm25_candidates,
            "rrf_k": config.rrf_k,
            "w_faiss": config.w_faiss,
            "w_bm25": config.w_bm25,
            "reranker": None,
            "project_kb": False,
            "trace_fused_top": config.trace_fused_top,
        },
        "question_count": len(rows),
        "candidate_passage_count": sum(len(row["candidate_passages"]) for row in rows),
        "labels_assigned": False,
        "human_adjudication_required": True,
    }
    return rows, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--jsonl-out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument(
        "--manifest-out", type=Path, default=DEFAULT_OUTPUT.with_suffix(".manifest.json")
    )
    args = parser.parse_args()
    for output in (args.jsonl_out, args.summary_out, args.manifest_out):
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite existing Gold review data: {output}")

    rows, manifest = build_pool(
        args.template.resolve(), args.source_root.resolve(), args.index_dir.resolve()
    )
    args.jsonl_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    jsonl_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    total = int(manifest["candidate_passage_count"])
    summary = [
        "# Gold Worklist V3 — human review required",
        "",
        f"- Questions: {len(rows)}",
        f"- Candidate passages: {total}",
        "- Pool: union of top-60 FAISS and top-60 BM25 plus full RRF union.",
        "- Labels: none assigned. Suggested judgments from old worklists are not imported.",
        (
            "- Passage plaintext is read from immutable metadata only during review; "
            "the worklist stores hashes, not copied content."
        ),
        "- Recall@60 cannot be computed until every retrieved top-60 item is adjudicated.",
        "- Preserve an independent holdout before using this set for tuning.",
        "",
    ]
    for row in rows:
        summary.append(
            f"- **{row['question_id']}** — "
            f"{len(row['candidate_passages'])} passages — {row['question']}"
        )
    created: list[Path] = []
    try:
        for path, content in (
            (args.jsonl_out, jsonl_text),
            (args.summary_out, "\n".join(summary) + "\n"),
            (args.manifest_out, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"),
        ):
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(content)
            created.append(path)
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    print(f"Built {len(rows)} questions / {total} unjudged candidates.")
    print(f"Worklist: {args.jsonl_out}")
    print(f"Manifest: {args.manifest_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
