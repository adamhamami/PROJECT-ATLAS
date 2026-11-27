"""Conservative JSONL training dataset validation."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)(password|api[_-]?key|secret)\s*[:=]\s*\S{8,}"),
]


@dataclass(frozen=True, slots=True)
class DatasetIssue:
    line: int
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class DatasetValidationReport:
    total_rows: int
    valid_rows: int
    duplicate_rows: int
    rejected_rows: int
    issues: tuple[DatasetIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "duplicate_rows": self.duplicate_rows,
            "rejected_rows": self.rejected_rows,
            "issues": [asdict(issue) for issue in self.issues],
        }


class TrainingDatasetValidator:
    def validate(self, path: Path | str, max_chars: int = 12000) -> DatasetValidationReport:
        file_path = Path(path)
        issues: list[DatasetIssue] = []
        seen: set[tuple[str, str]] = set()
        total = valid = duplicates = rejected = 0
        for line_number, line in enumerate(
            file_path.read_text(encoding="utf-8-sig").splitlines(), 1
        ):
            if not line.strip():
                continue
            total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                rejected += 1
                issues.append(DatasetIssue(line_number, "invalid_json", str(exc)))
                continue
            prompt, completion = self._extract(row)
            if not prompt or not completion:
                rejected += 1
                issues.append(
                    DatasetIssue(
                        line_number,
                        "missing_fields",
                        "Could not find a non-empty prompt and completion",
                    )
                )
                continue
            if len(prompt) + len(completion) > max_chars:
                rejected += 1
                issues.append(
                    DatasetIssue(line_number, "too_long", f"Example exceeds {max_chars} characters")
                )
                continue
            combined = prompt + "\n" + completion
            if any(pattern.search(combined) for pattern in _SECRET_PATTERNS):
                rejected += 1
                issues.append(
                    DatasetIssue(
                        line_number, "possible_secret", "Potential credential-like value detected"
                    )
                )
                continue
            key = (" ".join(prompt.casefold().split()), " ".join(completion.casefold().split()))
            if key in seen:
                duplicates += 1
                issues.append(
                    DatasetIssue(line_number, "duplicate", "Duplicate prompt/completion pair")
                )
                continue
            seen.add(key)
            valid += 1
        return DatasetValidationReport(total, valid, duplicates, rejected, tuple(issues))

    @staticmethod
    def _extract(row: Any) -> tuple[str, str]:
        if not isinstance(row, dict):
            return "", ""
        if isinstance(row.get("instruction"), str) and isinstance(row.get("output"), str):
            return row["instruction"].strip(), row["output"].strip()
        messages = row.get("messages")
        if isinstance(messages, list):
            users = [
                item.get("content", "")
                for item in messages
                if isinstance(item, dict) and item.get("role") == "user"
            ]
            assistants = [
                item.get("content", "")
                for item in messages
                if isinstance(item, dict) and item.get("role") == "assistant"
            ]
            if users and assistants:
                return str(users[-1]).strip(), str(assistants[-1]).strip()
        return "", ""
