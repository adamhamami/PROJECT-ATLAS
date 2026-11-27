"""Pre-fill AI-assisted Gold judgments without marking them human-reviewed."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_WORKLIST = ROOT / "reports" / "gold_adjudication_worklist_v3.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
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


def ollama_chat(base_url: str, model: str, prompt: str, timeout: float) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.1, "num_predict": 5000, "num_ctx": 8192},
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    message = result.get("message", {})
    content = message.get("content")
    if not isinstance(content, str):
        raise RuntimeError("Ollama returned no chat content")
    return content


def parse_json_array(content: str) -> list[dict[str, Any]]:
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("\n```", 1)[0]
    start = text.find("[")
    if start < 0:
        raise ValueError("AI response contains no JSON array")

    depth = 0
    in_string = False
    escaped = False
    end = None
    for position in range(start, len(text)):
        char = text[position]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                end = position + 1
                break
    if end is None:
        raise ValueError("AI response contains an unterminated JSON array")

    parsed = json.loads(text[start:end])
    if not isinstance(parsed, list):
        raise ValueError("AI response must be a JSON array")
    return parsed


def prefill(
    worklist_path: Path,
    output_path: Path,
    metadata_path: Path,
    base_url: str,
    model: str,
    batch_size: int,
    timeout: float,
    limit: int | None,
    ai_source_name: str | None = None,
) -> tuple[int, int]:
    rows = read_jsonl(worklist_path)
    metadata = read_jsonl(metadata_path)
    processed = 0
    judged = 0

    for row in rows:
        candidates = row.get("candidate_passages", [])
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start : start + batch_size]
            batch = [
                candidate
                for candidate in batch
                if candidate.get("suggested_judgment") in {None, "", "UNASSESSED"}
                or candidate.get("ai_assistance", {}).get("status") != "UNREVIEWED_PROPOSAL"
            ]
            if not batch:
                continue
            evidence: list[dict[str, Any]] = []
            for candidate in batch:
                metadata_id = str(candidate["metadata_index"])
                if not metadata_id.isdigit() or int(metadata_id) >= len(metadata):
                    raise ValueError(f"Invalid metadata index: {metadata_id}")
                source = metadata[int(metadata_id)]
                evidence.append(
                    {
                        "metadata_index": metadata_id,
                        "chunk_id": source.get("chunk_id"),
                        "source": f"{source.get('repository')}/{source.get('relative_path')}",
                        "content": str(source.get("content", ""))[:3000],
                    }
                )

            prompt = (
                "Tu es uniquement un pré-classeur AI. Le résultat sera relu par un humain.\n"
                "Pour chaque passage, décide RELEVANT, PARTIAL ou IRRELEVANT et écris une "
                "rationale spécifique en français.\n"
                f"Question: {row['question']}\n\n"
                "Réponds strictement avec un tableau JSON sans markdown. "
                "Chaque objet doit contenir metadata_index, judgment, rationale. "
                "NE JAMAIS modifier un jugement humain: ces propositions ne deviennent pas "
                "un jugement humain.\n\n"
                f"Passages: {json.dumps(evidence, ensure_ascii=False)}"
            )
            result = parse_json_array(ollama_chat(base_url, model, prompt, timeout))
            by_id = {str(item.get("metadata_index")): item for item in result}

            for candidate in batch:
                metadata_id = str(candidate["metadata_index"])
                proposal = by_id.get(metadata_id)
                if not isinstance(proposal, dict):
                    continue
                judgment = proposal.get("judgment")
                rationale = str(proposal.get("rationale", "")).strip()
                if judgment not in {"RELEVANT", "PARTIAL", "IRRELEVANT"} or not rationale:
                    continue
                candidate["suggested_judgment"] = judgment
                candidate["suggested_rationale"] = rationale
                candidate["ai_assistance"] = {
                    "source": ai_source_name or model,
                    "status": "UNREVIEWED_PROPOSAL",
                }
                judged += 1
                processed += 1
                if limit is not None and processed >= limit:
                    write_jsonl_atomic(output_path, rows)
                    return processed, judged

            write_jsonl_atomic(output_path, rows)

    return processed, judged


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worklist", type=Path, default=DEFAULT_WORKLIST)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_WORKLIST.with_name("gold_adjudication_worklist_v3_ai.jsonl"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=ROOT / "vendor/hybrid_rag_source_normalized/data/indexes/metadata.jsonl",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen3-rag:8b")
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse an existing AI worklist and only fill remaining proposals",
    )
    args = parser.parse_args()
    if args.output.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite existing AI worklist: {args.output}")
    if args.resume and not args.output.exists():
        raise FileNotFoundError(f"Cannot resume missing AI worklist: {args.output}")
    if not 1 <= args.batch_size <= 10:
        raise ValueError("batch-size must be between 1 and 10")

    processed, judged = prefill(
        (args.output if args.resume else args.worklist).resolve(),
        args.output.resolve(),
        args.metadata.resolve(),
        args.base_url,
        args.model,
        args.batch_size,
        args.timeout,
        args.limit,
        args.model,
    )
    print(f"AI proposals written: {judged}/{processed} candidates")
    print(f"Human review remains required: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
