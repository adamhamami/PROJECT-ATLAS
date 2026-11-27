"""Human adjudication CLI for claim-to-source faithfulness review rows.

This tool never assigns model-generated judgments. It records a named human
reviewer decision for each answer claim against the exact cited excerpts.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

ALLOWED = {
    "SUPPORTED",
    "PARTIALLY_SUPPORTED",
    "UNSUPPORTED",
    "CITATION_MISMATCH",
    "UNCITED",
}


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("Faithfulness review file must contain JSON objects")
    return rows


def _write_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _ask_judgment(cited_ids: list[str], has_evidence: bool) -> str | None:
    options = ", ".join(sorted(ALLOWED))
    if not cited_ids:
        print("Aucune citation présente : choisir UNCITED ou UNSUPPORTED après examen.")
    while True:
        value = input(f"Décision [{options}; SKIP] : ").strip().upper()
        if value == "SKIP":
            return None
        if value in ALLOWED:
            if cited_ids and value == "UNCITED":
                print("UNCITED n'est cohérent que si la claim ne comporte aucune citation.")
                continue
            if not cited_ids and value in {"SUPPORTED", "PARTIALLY_SUPPORTED", "CITATION_MISMATCH"}:
                print("Sans citation, ne pas marquer la claim comme soutenue par une source citée.")
                continue
            if cited_ids and not has_evidence and value in {"SUPPORTED", "PARTIALLY_SUPPORTED"}:
                print(
                    "Aucun extrait cité n'est disponible : "
                    "choisir CITATION_MISMATCH ou UNSUPPORTED."
                )
                continue
            return value
        print("Décision invalide.")


def review(path: Path, reviewer_id: str) -> dict[str, int]:
    rows = _read_rows(path)
    reviewer_id = reviewer_id.strip()
    if not reviewer_id:
        raise ValueError("reviewer_id is required")
    counts = {label: 0 for label in (*sorted(ALLOWED), "PENDING")}

    for row in rows:
        human = row.setdefault("human_review", {})
        current = human.get("judgment", "PENDING")
        if current in ALLOWED and str(human.get("rationale", "")).strip():
            counts[current] += 1
            continue

        print("\n" + "=" * 88)
        print(f"Review ID : {row.get('review_id')}")
        print(f"Question  : {row.get('query')}")
        print(f"Affirmation : {row.get('claim_text')}")
        print(f"Citations : {row.get('cited_source_ids')}")
        evidence = row.get("candidate_evidence", [])
        if evidence:
            for source in evidence:
                print("\n--- SOURCE ---")
                print(f"ID : {source.get('citation_id')} | chunk : {source.get('chunk_id')}")
                print(f"Chemin : {source.get('source')}")
                print(str(source.get("content_excerpt_redacted", ""))[:5000])
        else:
            print("Aucun extrait de source cité n'est disponible dans ce dossier de revue.")

        cited_ids = list(row.get("cited_source_ids") or [])
        evidence_verified = bool(row.get("evidence_excerpt_hashes_verified"))
        if cited_ids and evidence and not evidence_verified:
            print(
                "AVERTISSEMENT : hash de l'extrait non vérifié. "
                "Les labels positifs seront interdits."
            )
        judgment = _ask_judgment(cited_ids, bool(evidence) and evidence_verified)
        if judgment is None:
            counts["PENDING"] += 1
            continue
        rationale = input("Justification humaine (obligatoire) : ").strip()
        if not rationale:
            print("Justification vide : claim laissée en attente.")
            counts["PENDING"] += 1
            continue
        human.update(
            {
                "judgment": judgment,
                "rationale": rationale,
                "reviewer_id": reviewer_id,
                "reviewed_at": datetime.now().astimezone().isoformat(),
            }
        )
        _write_atomic(path, rows)
        counts[judgment] += 1

    pending = sum(
        1
        for row in rows
        if row.get("human_review", {}).get("judgment") not in ALLOWED
        or not str(row.get("human_review", {}).get("rationale", "")).strip()
    )
    summary = {
        "reviewer_id": reviewer_id,
        "reviewed_at": datetime.now().astimezone().isoformat(),
        "claim_count": len(rows),
        "pending_claims": pending,
        "counts": {
            label: sum(
                1 for row in rows if row.get("human_review", {}).get("judgment", "PENDING") == label
            )
            for label in (*sorted(ALLOWED), "PENDING")
        },
        "semantic_review_source": str(path.resolve()),
        "note": "Human judgments only; no automated entailment classifier was used.",
    }
    summary_path = path.with_suffix(".review_summary.json")
    if summary_path.exists():
        summary_path = path.with_name(path.stem + "_review_summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nClaims : {len(rows)} | en attente : {pending}")
    print(f"Résumé : {summary_path}")
    return summary["counts"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-file", type=Path, required=True)
    parser.add_argument("--reviewer-id", required=True)
    args = parser.parse_args()
    review(args.review_file.resolve(), args.reviewer_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
