"""Deterministic citation-reference validation (not semantic entailment)."""

from __future__ import annotations

import re

_CITATION_PATTERN = re.compile(r"\[S(\d+)\]")


def validate_source_citations(answer: str, source_count: int) -> dict[str, object]:
    referenced = [int(value) for value in _CITATION_PATTERN.findall(answer)]
    invalid = sorted({value for value in referenced if value < 1 or value > source_count})
    valid = sorted({value for value in referenced if 1 <= value <= source_count})
    return {
        "referenced_source_numbers": sorted(set(referenced)),
        "valid_source_numbers": valid,
        "invalid_source_numbers": invalid,
        "has_invalid_citations": bool(invalid),
        "semantic_support_verified": False,
    }
