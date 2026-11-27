"""Interactive human adjudication CLI for Gold V3. No model-generated labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from atlas.core.security import redact_secret_like_text  # noqa: E402

DEFAULT_WORKLIST = ROOT / "reports" / "gold_adjudication_worklist_v3.jsonl"
DEFAULT_METADATA = (
    ROOT / "vendor" / "hybrid_rag_source_normalized" / "data" / "indexes" / "metadata.jsonl"
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_triage(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    result: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(path):
        question_id = str(row.get("question_id", "")).strip()
        advice = row.get("ai_triage")
        if question_id and isinstance(advice, dict):
            result[question_id] = advice
    return result


def _advisory_map(advice: dict[str, Any]) -> dict[str, dict[str, Any]]:
    passages = advice.get("passages", [])
    if not isinstance(passages, list):
        return {}
    return {
        str(item.get("metadata_index")): item
        for item in passages
        if isinstance(item, dict) and str(item.get("metadata_index", ""))
    }


def _show_advisory(advice: dict[str, Any], metadata_id: str) -> None:
    item = _advisory_map(advice).get(metadata_id)
    if not item:
        return
    print(
        "[AVIS IA — non autoritatif, ne remplace pas votre jugement] "
        f"suggestion={item.get('suggested_judgment')} "
        f"confiance={item.get('confidence')} "
        f"source={item.get('source')}"
    )
    print(f"raison : {item.get('rationale', '')}")


def _strip_advisory(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        row.pop("ai_triage", None)


def _prompt_judgment() -> str | None:
    while True:
        value = (
            input("Jugement [R=RELEVANT / P=PARTIAL / I=IRRELEVANT / S=skip] : ").strip().upper()
        )
        if value == "S":
            return None
        if value in {"R", "P", "I"}:
            return {"R": "RELEVANT", "P": "PARTIAL", "I": "IRRELEVANT"}[value]
        print("Entrée invalide.")


def review(
    source_path: Path,
    output_path: Path,
    metadata_path: Path,
    reviewer_id: str,
    *,
    triage_path: Path | None = None,
    show_ai_triage: bool = False,
    review_order_path: Path | None = None,
) -> None:
    rows = _read_jsonl(output_path) if output_path.exists() else _read_jsonl(source_path)
    if not rows:
        raise ValueError("The Gold worklist is empty")
    _strip_advisory(rows)
    if review_order_path is not None:
        order = {
            str(row["question_id"]): int(row["sequence"])
            for row in _read_jsonl(review_order_path)
            if str(row.get("question_id", "")) and str(row.get("sequence", "")).isdigit()
        }
        rows.sort(key=lambda row: order.get(str(row.get("question_id")), 1_000_000))
    triage = _load_triage(triage_path)
    if triage and not show_ai_triage:
        print(
            "AI advisory sidecar loaded but hidden by default "
            "(use --show-ai-triage only for a second-pass check)."
        )
    metadata = _read_jsonl(metadata_path)
    reviewer_id = reviewer_id.strip()
    if not reviewer_id:
        raise ValueError("reviewer_id is required")
    _write_jsonl_atomic(output_path, rows)

    for row in rows:
        audit = row.setdefault("human_adjudication", {})
        if audit.get("status") == "HUMAN_REVIEWED":
            continue
        question_id = str(row["question_id"])
        print("\n" + "=" * 92)
        print(f"{question_id}: {row['question']}")
        print(f"Passages à examiner : {len(row.get('candidate_passages', []))}")
        judgment_rows = {
            str(item.get("metadata_index")): item
            for item in audit.get("passage_judgments", [])
            if isinstance(item, dict)
        }

        for candidate in row.get("candidate_passages", []):
            metadata_id = str(candidate["metadata_index"])
            if not metadata_id.isdigit() or int(metadata_id) >= len(metadata):
                raise ValueError(
                    f"{question_id}: metadata_index {metadata_id!r} is outside metadata bounds"
                )
            current = judgment_rows.get(metadata_id, {})
            if (
                current.get("judgment") in {"RELEVANT", "PARTIAL", "IRRELEVANT"}
                and str(current.get("rationale", "")).strip()
            ):
                continue
            print("\n" + "-" * 72)
            print(f"metadata_index={metadata_id} | chunk_id={candidate.get('chunk_id')}")
            print(f"source={candidate.get('repository')}/{candidate.get('relative_path')}")
            print(f"retrieval ranks={candidate.get('candidate_ranks', {})}")
            if show_ai_triage:
                _show_advisory(triage.get(question_id, {}), metadata_id)
            source_passage = metadata[int(metadata_id)]
            source_content = str(source_passage.get("content", ""))
            expected_hash = candidate.get("content_sha256")
            actual_hash = hashlib.sha256(source_content.encode("utf-8")).hexdigest()
            if candidate.get("chunk_id") != source_passage.get("chunk_id"):
                raise ValueError(
                    f"{question_id}/{metadata_id}: chunk_id does not match immutable metadata"
                )
            if expected_hash and expected_hash != actual_hash:
                raise ValueError(
                    f"{question_id}/{metadata_id}: content hash does not match immutable metadata"
                )
            safe_content = redact_secret_like_text(source_content)
            print(safe_content[:6000])
            if len(safe_content) > 6000:
                print(
                    "[Affichage tronqué à 6000 caractères ; le passage complet "
                    "reste dans le corpus immuable.] "
                )
            if safe_content != source_content:
                print("[AVERTISSEMENT : motifs de credentials masqués à l'affichage.] ")
            judgment = _prompt_judgment()
            if judgment is None:
                continue
            rationale = input("Justification humaine spécifique à ce passage : ").strip()
            if not rationale:
                print("Justification obligatoire ; passage laissé en attente.")
                continue
            judgment_rows[metadata_id] = {
                "metadata_index": metadata_id,
                "judgment": judgment,
                "rationale": rationale,
            }
            audit["passage_judgments"] = [
                judgment_rows[key] for key in sorted(judgment_rows, key=lambda item: int(item))
            ]
            audit["status"] = "IN_PROGRESS"
            _write_jsonl_atomic(output_path, rows)

        # Do not mark a question reviewed while any candidate is pending.
        pending = [
            item
            for item in audit.get("passage_judgments", [])
            if item.get("judgment") not in {"RELEVANT", "PARTIAL", "IRRELEVANT"}
            or not str(item.get("rationale", "")).strip()
        ]
        if pending:
            print(f"{question_id}: {len(pending)} jugement(s) restent à effectuer. Sauvegardé.")
            continue

        additional = audit.get("additional_relevant_passages", [])
        known_ids = {str(item["metadata_index"]) for item in row.get("candidate_passages", [])}
        while (
            input("Un passage RELEVANT existe-t-il hors de cette liste ? [y/N] : ").strip().lower()
            == "y"
        ):
            metadata_id = input("metadata_index supplémentaire : ").strip()
            if (
                not metadata_id.isdigit()
                or int(metadata_id) < 0
                or int(metadata_id) >= len(metadata)
            ):
                print("Index metadata invalide.")
                continue
            if metadata_id in known_ids or any(
                str(item["metadata_index"]) == metadata_id for item in additional
            ):
                print("Ce passage est déjà enregistré.")
                continue
            passage = metadata[int(metadata_id)]
            print(
                f"chunk_id={passage.get('chunk_id')} | "
                f"source={passage.get('repository')}/"
                f"{passage.get('relative_path')}"
            )
            safe_content = redact_secret_like_text(str(passage.get("content", "")))
            print(safe_content[:6000])
            rationale = input("Pourquoi ce passage soutient-il directement la réponse ? : ").strip()
            if not rationale:
                print("Justification obligatoire.")
                continue
            additional.append(
                {
                    "metadata_index": metadata_id,
                    "chunk_id": str(passage.get("chunk_id", "")),
                    "content_sha256": hashlib.sha256(
                        str(passage.get("content", "")).encode("utf-8")
                    ).hexdigest(),
                    "judgment": "RELEVANT",
                    "rationale": rationale,
                }
            )
            audit["additional_relevant_passages"] = additional
            _write_jsonl_atomic(output_path, rows)

        relevant_ids = sorted(
            [
                str(item["metadata_index"])
                for item in audit.get("passage_judgments", [])
                if item["judgment"] == "RELEVANT"
            ]
            + [str(item["metadata_index"]) for item in additional],
            key=int,
        )
        while True:
            answerable_raw = (
                input("La réponse est-elle soutenue par le corpus complet ? [y/n] : ")
                .strip()
                .lower()
            )
            if answerable_raw in {"y", "n"}:
                answerable = answerable_raw == "y"
                if answerable and not relevant_ids:
                    print(
                        "Impossible : aucune preuve RELEVANT n'est enregistrée. "
                        "Revoir les passages ou ajouter une preuve."
                    )
                    continue
                if not answerable and relevant_ids:
                    print(
                        "Impossible : des passages RELEVANT sont enregistrés. "
                        "Corriger les jugements si nécessaire."
                    )
                    continue
                break
            print("Répondre y ou n.")
        notes = input("Notes globales du reviewer (obligatoires) : ").strip()
        if not notes:
            print("Question laissée IN_PROGRESS : notes globales obligatoires.")
            continue
        audit.update(
            {
                "answerable": answerable,
                "relevant_metadata_indices": relevant_ids,
                "reviewer_notes": notes,
                "reviewer_id": reviewer_id,
                "reviewed_at": datetime.now().astimezone().isoformat(),
                "status": "HUMAN_REVIEWED",
            }
        )
        _write_jsonl_atomic(output_path, rows)
        print(f"{question_id}: HUMAN_REVIEWED et sauvegardé.")

    print(f"\nWorklist review enregistrée : {output_path}")
    print("Le validateur officiel doit encore vérifier les qrels et les références immuables.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worklist", type=Path, default=DEFAULT_WORKLIST)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--reviewer-id", required=True)
    parser.add_argument("--ai-triage", type=Path, default=None)
    parser.add_argument("--review-order", type=Path, default=None)
    parser.add_argument("--show-ai-triage", action="store_true")
    args = parser.parse_args()
    output = args.output or args.worklist.with_name(args.worklist.stem + "_reviewed.jsonl")
    review(
        args.worklist.resolve(),
        output.resolve(),
        args.metadata.resolve(),
        args.reviewer_id,
        triage_path=args.ai_triage.resolve() if args.ai_triage else None,
        show_ai_triage=args.show_ai_triage,
        review_order_path=args.review_order.resolve() if args.review_order else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
