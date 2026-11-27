"""Export a human faithfulness-review worklist from a functional acceptance report.

This tool only prepares review rows. It does not infer entailment or assign scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CITATION_RE = re.compile(r"\[(S\d+)\]")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ0-9])")


def _split_claims(answer: str) -> list[str]:
    return [part.strip() for part in SENTENCE_SPLIT.split(answer) if part.strip()]


def build_review_rows(report: dict[str, Any], report_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in report.get("generation_cases", []):
        answer = str(
            case.get("answer_for_human_review_redacted")
            or case.get("answer_excerpt_redacted")
            or ""
        )
        evidence = case.get("evidence_sources_for_human_review") or []
        sources = {
            str(source.get("citation_id")): source
            for source in evidence
            if isinstance(source, dict) and source.get("citation_id")
        }
        evidence_hash_status: dict[str, bool] = {}
        for source_id, source in sources.items():
            integrity = source.get("evidence_integrity")
            expected_excerpt_hash = (
                integrity.get("shown_excerpt_sha256") if isinstance(integrity, dict) else None
            )
            observed_excerpt_hash = source.get("content_excerpt_sha256")
            evidence_hash_status[source_id] = bool(
                isinstance(expected_excerpt_hash, str)
                and expected_excerpt_hash == observed_excerpt_hash
            )
        for index, claim in enumerate(_split_claims(answer), 1):
            cited_ids = sorted(set(CITATION_RE.findall(claim)))
            rows.append(
                {
                    "schema_version": "1.0",
                    "review_id": f"{case.get('case_id', 'case')}-claim-{index:03d}",
                    "case_id": case.get("case_id"),
                    "query": case.get("query"),
                    "claim_text": claim,
                    "cited_source_ids": cited_ids,
                    "candidate_evidence": [
                        sources[source_id] for source_id in cited_ids if source_id in sources
                    ],
                    "evidence_excerpt_hashes_verified": all(
                        evidence_hash_status.get(source_id, False) for source_id in cited_ids
                    )
                    if cited_ids
                    else False,
                    "citation_mapping_status": (
                        "IDS_AND_EXCERPT_HASHES_VERIFIED"
                        if cited_ids
                        and all(
                            source_id in sources and evidence_hash_status.get(source_id, False)
                            for source_id in cited_ids
                        )
                        else "IDS_PRESENT_BUT_EXCERPT_HASH_UNVERIFIED"
                        if cited_ids and all(source_id in sources for source_id in cited_ids)
                        else "NO_CITATION"
                        if not cited_ids
                        else "MISSING_EVIDENCE_EXCERPT"
                    ),
                    "human_review": {
                        "judgment": "PENDING",
                        "rationale": "",
                        "reviewer_id": "",
                        "reviewed_at": None,
                    },
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report_path = args.report.resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = build_review_rows(report, report_path)
    if not rows:
        raise ValueError("No generation claims found in the supplied acceptance report")
    output = args.output or report_path.with_name("faithfulness_human_review.jsonl")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite review worklist: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = {
        "created_at": datetime.now(UTC).isoformat(),
        "source_report": str(report_path),
        "source_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "claim_count": len(rows),
        "labels_assigned": False,
        "instruction": (
            "Human reviewers must judge each claim against the exact cited evidence; "
            "this file contains no automated faithfulness score."
        ),
    }
    meta_path = output.with_suffix(".manifest.json")
    if meta_path.exists():
        output.unlink(missing_ok=True)
        raise FileExistsError(f"Refusing to overwrite review manifest: {meta_path}")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Created {len(rows)} human-review rows: {output}")
    print("No semantic judgments or faithfulness scores were generated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
