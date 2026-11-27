"""Verify the protected RAG index/cache bytes and metadata row integrity."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("reports/integration_20261123/protected_assets_sha256.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/protected_assets_verification.json"),
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    checks = []
    for raw_path, expected in manifest.items():
        if not isinstance(expected, dict) or "sha256" not in expected:
            continue
        path = Path(raw_path)
        actual = sha256(path) if path.is_file() else None
        checks.append(
            {
                "path": raw_path,
                "exists": path.is_file(),
                "expected_sha256": expected["sha256"],
                "actual_sha256": actual,
                "matches": actual == expected["sha256"],
            }
        )
    metadata_path = Path("vendor/hybrid_rag_source_normalized/data/indexes/metadata.jsonl")
    row_count = 0
    invalid_lines = []
    with metadata_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            row_count += 1
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("content"), str):
                    invalid_lines.append(line_number)
            except json.JSONDecodeError:
                invalid_lines.append(line_number)
    expected_rows = int(manifest.get("metadata_rows", -1))
    passed = (
        all(item["matches"] for item in checks) and row_count == expected_rows and not invalid_lines
    )
    report = {
        "schema_version": "1.0",
        "status": "PASS_PROTECTED_ASSET_INTEGRITY" if passed else "FAIL_PROTECTED_ASSET_INTEGRITY",
        "created_at": datetime.now(UTC).isoformat(),
        "checks": checks,
        "metadata_rows_expected": expected_rows,
        "metadata_rows_actual": row_count,
        "metadata_invalid_lines": invalid_lines,
        "note": "This verifies byte preservation and JSONL structure; it does not load the FAISS binary or prove vector/row alignment.",  # noqa: E501
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
