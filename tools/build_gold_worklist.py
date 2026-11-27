"""Build a versioned human-adjudication worklist from immutable corpus evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = (
    ROOT / "vendor" / "hybrid_rag_source_normalized" / "reports" / "expert_audit_20261122_051100"
)
DEFAULT_TEMPLATE = AUDIT_DIR / "gold_audited_TEMPLATE.jsonl"
DEFAULT_CANDIDATES = AUDIT_DIR / "semantic_candidates_C01_C25.jsonl"
DEFAULT_METADATA = (
    ROOT / "vendor" / "hybrid_rag_source_normalized" / "data" / "indexes" / "metadata.jsonl"
)
DEFAULT_JSONL = ROOT / "reports" / "gold_adjudication_worklist_v2.jsonl"
DEFAULT_SUMMARY = ROOT / "reports" / "gold_adjudication_summary_v2.md"
JUDGMENTS = {"RELEVANT", "PARTIAL", "IRRELEVANT"}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def build(
    template_path: Path,
    metadata_path: Path,
    candidates_path: Path = DEFAULT_CANDIDATES,
) -> list[dict[str, Any]]:
    """Create a review worklist; lexical/heuristic labels are suggestions only."""
    questions = load_jsonl(template_path)
    metadata = load_jsonl(metadata_path)
    candidates = load_jsonl(candidates_path)
    if len(questions) != 25:
        raise ValueError(f"Expected 25 corpus questions, found {len(questions)}")

    by_index = {str(index): row for index, row in enumerate(metadata)}
    candidate_groups: dict[str, list[dict[str, Any]]] = {str(row["id"]): [] for row in questions}
    for row in candidates:
        question_id = str(row.get("question_id", ""))
        if question_id not in candidate_groups:
            raise ValueError(f"Candidate references unknown question: {question_id}")
        raw_index = row.get("metadata_id")
        try:
            metadata_index = int(raw_index)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{question_id}: invalid candidate metadata ID {raw_index!r}") from exc
        if str(metadata_index) != str(raw_index).strip():
            raise ValueError(f"{question_id}: non-canonical candidate metadata ID {raw_index!r}")
        source = by_index.get(str(metadata_index))
        if source is None:
            raise ValueError(f"{question_id}: candidate metadata index {metadata_index} is missing")
        if source.get("chunk_id") != row.get("chunk_id"):
            raise ValueError(
                f"{question_id}: candidate chunk ID does not match metadata index {metadata_index}"
            )
        content = row.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{question_id}: candidate {metadata_index} has no content")
        if content != source.get("content"):
            raise ValueError(
                f"{question_id}: candidate {metadata_index} content differs from immutable metadata"
            )
        suggested = row.get("human_judgment")
        if suggested not in JUDGMENTS:
            suggested = "UNASSESSED"

        candidate_groups[question_id].append(
            {
                "metadata_index": str(metadata_index),
                "candidate_rank": int(row.get("candidate_rank", 0)),
                "chunk_id": row.get("chunk_id"),
                "repository": row.get("repository"),
                "relative_path": row.get("relative_path"),
                "language": row.get("language"),
                "content": content,
                # These fields are carried over as candidate hints only. The audit
                # manifest says this file is lexical triage, not adjudicated qrels.
                "suggested_judgment": suggested,
                "suggested_rationale": str(row.get("judgment_rationale", "")),
            }
        )

    worklist: list[dict[str, Any]] = []
    for question in questions:
        question_id = str(question["id"])
        passages = sorted(candidate_groups[question_id], key=lambda item: item["candidate_rank"])
        indices = [item["metadata_index"] for item in passages]
        if len(indices) != len(set(indices)):
            raise ValueError(f"{question_id}: duplicate candidate metadata indices")
        worklist.append(
            {
                "schema_version": "2.0",
                "question_id": question_id,
                "question_type": question.get("type"),
                "question": question["question"],
                "answerable_hypothesis": question.get("answerable"),
                "weak_regex_must": question.get("must", []),
                "weak_regex_candidate_metadata_indices": question.get("relevant_ids", []),
                "candidate_source": candidates_path.name,
                "candidate_metadata_indices": indices,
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
    total = sum(len(item["candidate_passages"]) for item in worklist)
    if total == 0:
        raise ValueError("The semantic candidate file contains no reviewable passages")
    return worklist


def render_summary(worklist: list[dict[str, Any]]) -> str:
    candidate_count = sum(len(item["candidate_passages"]) for item in worklist)
    lines = [
        "# Gold Set v2 — Human semantic adjudication worklist",
        "",
        (
            "This is a review copy. Original Gold, metadata, index and vendor sources "
            "remain unchanged."
        ),
        "Candidate judgments/rationales are triage hints only; they are NOT approved human labels.",
        "Every candidate passage must receive an explicit human judgment and rationale.",
        f"Questions: {len(worklist)} · candidate passages: {candidate_count}",
        "",
        "## Review rules",
        "",
        "1. Judge each passage independently: `RELEVANT`, `PARTIAL`, or `IRRELEVANT`.",
        "2. `RELEVANT` means the passage directly supports an answer to the question.",
        (
            "3. `PARTIAL` means useful but insufficient or only indirectly related; "
            "it is not counted in binary qrels."
        ),
        "4. `IRRELEVANT` means it does not support the requested answer.",
        (
            "5. Write a passage-specific rationale; do not copy the suggested "
            "rationale without checking the full text."
        ),
        (
            "6. Decide question-level `answerable` from corpus evidence, not merely "
            "from whether the top-40 list contains a relevant passage."
        ),
        (
            "7. When candidates are insufficient, search the full corpus before "
            "marking a question unanswerable."
        ),
        (
            "8. Fill reviewer identity and timezone-aware review timestamp; set status "
            "to `HUMAN_REVIEWED` only after completing every judgment."
        ),
        "9. Preserve a separate holdout if this set is used for tuning.",
        "",
        "## Questions",
        "",
        "| ID | Candidates | Answerability hypothesis | Question |",
        "|---|---:|---:|---|",
    ]
    for item in worklist:
        question = item["question"].replace("|", r"\|")
        lines.append(
            f"| {item['question_id']} | {len(item['candidate_passages'])} | "
            f"{item['answerable_hypothesis']} | {question} |"
        )
    return "\n".join(lines) + "\n"


def _write_exclusive(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--jsonl-out", type=Path, default=DEFAULT_JSONL)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument(
        "--force", action="store_true", help="Explicitly replace existing v2 worklist files"
    )
    args = parser.parse_args()

    if not args.force and (args.jsonl_out.exists() or args.summary_out.exists()):
        raise FileExistsError(
            "A v2 worklist output already exists. Inspect/back it up, or pass --force explicitly."
        )
    worklist = build(args.template, args.metadata, args.candidates)
    jsonl_content = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in worklist)
    summary_content = render_summary(worklist)

    if args.force:
        # --force is an explicit destructive operation; write complete temp files
        # before replacing either destination.
        import os
        import tempfile

        staged: list[tuple[Path, Path]] = []
        try:
            for target, content in (
                (args.jsonl_out, jsonl_content),
                (args.summary_out, summary_content),
            ):
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    "w", encoding="utf-8", newline="\n", dir=target.parent, delete=False
                ) as stream:
                    stream.write(content)
                    staged.append((Path(stream.name), target))
            for temporary, target in staged:
                os.replace(temporary, target)
        finally:
            for temporary, _ in staged:
                temporary.unlink(missing_ok=True)
    else:
        created: list[Path] = []
        try:
            _write_exclusive(args.jsonl_out, jsonl_content)
            created.append(args.jsonl_out)
            _write_exclusive(args.summary_out, summary_content)
            created.append(args.summary_out)
        except Exception:
            for path in created:
                path.unlink(missing_ok=True)
            raise

    print(
        f"Built {len(worklist)} questions with "
        f"{sum(len(x['candidate_passages']) for x in worklist)} candidate passages"
    )
    print(f"JSONL: {args.jsonl_out}")
    print(f"Summary: {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
