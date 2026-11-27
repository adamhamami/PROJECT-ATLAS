"""Freeze and hash the Gold V3 worklist, then seal a deterministic holdout split.

This tool never changes relevance labels. It produces a canonical copy, provenance
hashes and a review order. The output worklist remains PENDING_HUMAN_REVIEW.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKLIST = ROOT / "reports" / "gold_adjudication_worklist_v3.jsonl"
DEFAULT_METADATA = (
    ROOT / "vendor" / "hybrid_rag_source_normalized" / "data" / "indexes" / "metadata.jsonl"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def canonical_line(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


def split_for(question_id: str, seed: str, holdout_fraction: float) -> str:
    digest = hmac.new(seed.encode("utf-8"), question_id.encode("utf-8"), hashlib.sha256).digest()
    rank = int.from_bytes(digest[:4], "big") / 2**32
    return "holdout" if rank < holdout_fraction else "calibration"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worklist", type=Path, default=DEFAULT_WORKLIST)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", default="atlas-gold-v3")
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--expected-questions", type=int, default=25)
    args = parser.parse_args(argv)

    if not 0.0 < args.holdout_fraction < 0.5:
        raise ValueError("holdout_fraction must be between 0 and 0.5")
    worklist = args.worklist.resolve()
    metadata = args.metadata.resolve()
    if not worklist.is_file():
        raise FileNotFoundError(worklist)
    if not metadata.is_file():
        raise FileNotFoundError(metadata)

    rows = read_jsonl(worklist)
    if len(rows) != args.expected_questions:
        raise ValueError(f"Expected {args.expected_questions} questions, found {len(rows)}")
    question_ids = [str(row.get("question_id", "")).strip() for row in rows]
    if any(not value for value in question_ids) or len(set(question_ids)) != len(question_ids):
        raise ValueError("question_id values must be non-empty and unique")

    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    output_dir = (args.output_dir or ROOT / "reports" / f"gold_v3_freeze_{stamp}").resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    frozen_path = output_dir / "worklist_frozen.jsonl"
    frozen_path.write_text("".join(canonical_line(row) for row in rows), encoding="utf-8")
    frozen_hash = sha256_file(frozen_path)
    source_hash = sha256_file(worklist)
    metadata_hash = sha256_file(metadata)

    split_rows: list[dict[str, Any]] = []
    review_order: list[dict[str, Any]] = []
    holdout_count = 0
    for _, question_id in zip(rows, question_ids, strict=True):
        split = split_for(question_id, args.seed, args.holdout_fraction)
        holdout_count += int(split == "holdout")
        split_rows.append(
            {
                "question_id": question_id,
                "split": split,
                "sealed_until_calibration_signoff": split == "holdout",
            }
        )
        review_order.append(
            {
                "question_id": question_id,
                "split": split,
                "sequence": 0,
            }
        )
    order = {"calibration": 0, "holdout": 1}
    review_order.sort(key=lambda item: (order[item["split"]], item["question_id"]))
    for sequence, item in enumerate(review_order, 1):
        item["sequence"] = sequence

    (output_dir / "split_manifest.jsonl").write_text(
        "".join(canonical_line(row) for row in split_rows), encoding="utf-8"
    )
    (output_dir / "review_order.jsonl").write_text(
        "".join(canonical_line(row) for row in review_order), encoding="utf-8"
    )

    candidate_count = sum(
        len(row.get("candidate_metadata_indices") or row.get("candidate_passages") or [])
        for row in rows
    )
    pending_count = sum(
        1 for row in rows if (row.get("human_adjudication") or {}).get("status") != "HUMAN_REVIEWED"
    )
    manifest = {
        "schema_version": "1.0",
        "created_at": datetime.now(UTC).isoformat(),
        "source_worklist": str(worklist),
        "source_worklist_sha256": source_hash,
        "frozen_worklist_sha256": frozen_hash,
        "immutable_metadata_sha256": metadata_hash,
        "question_count": len(rows),
        "candidate_count": candidate_count,
        "pending_question_count": pending_count,
        "ai_proposal_count": sum(
            1
            for row in rows
            for candidate in row.get("candidate_passages", [])
            if isinstance(candidate, dict) and candidate.get("suggested_judgment")
        ),
        "holdout_seed": args.seed,
        "holdout_fraction": args.holdout_fraction,
        "holdout_question_count": holdout_count,
        "reviewer_gate_status": "PENDING_HUMAN_REVIEW",
        "policy": (
            "The frozen worklist contains no new labels. AI advisory data must live in a "
            "separate sidecar and must never satisfy the human Gold gate."
        ),
    }
    (output_dir / "freeze_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Frozen worklist: {frozen_path}")
    print(f"Manifest: {output_dir / 'freeze_manifest.json'}")
    print(
        f"questions={len(rows)} candidates={candidate_count} "
        f"holdout={holdout_count} pending={pending_count}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
