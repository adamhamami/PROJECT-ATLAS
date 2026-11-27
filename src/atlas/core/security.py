"""Prompt-boundary redaction for high-confidence credential-like strings.

This is defense in depth for retrieved corpora, web results, memory and tool
outputs. It is not a secret scanner or a guarantee that every credential format
is recognized; real credentials must still be revoked and removed at source.
"""

from __future__ import annotations

import re
from typing import Any

REDACTION_MARKER = "[REDACTED_SECRET_LIKE_VALUE]"

_SECRET_PATTERNS = (
    # OpenAI-style secret keys, including project-prefixed keys.
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    # GitHub fine-grained/classic token families.
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    # Slack token families.
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
    # AWS access key IDs.
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    # Explicit bearer credentials in logs/config examples.
    re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._~+/-]{20,}={0,2}"),
    # PEM private-key blocks.
    re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
        r".*?-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
        re.DOTALL,
    ),
)


def redact_secret_like_text(value: str) -> str:
    """Replace recognized high-confidence credential forms in untrusted text."""
    redacted = value
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            redacted = pattern.sub(lambda match: f"{match.group(1)}{REDACTION_MARKER}", redacted)
        else:
            redacted = pattern.sub(REDACTION_MARKER, redacted)
    return redacted


def redact_secret_like_value(value: Any) -> Any:
    """Recursively redact strings in JSON-like metadata without changing shape."""
    if isinstance(value, str):
        return redact_secret_like_text(value)
    if isinstance(value, dict):
        return {key: redact_secret_like_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_secret_like_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_secret_like_value(item) for item in value)
    return value


# A retrieved passage, web snippet, memory or tool result must not be able to
# close the <reference_data> boundary or impersonate a chat role marker.
_UNTRUSTED_MARKUP = re.compile(
    r"(?i)<\s*/?\s*(?:reference_data|system|user|assistant|tool|instructions?)\s*>"
    r"|<\|\s*(?:system|user|assistant|tool|im_start|im_end)\s*\|>"
)


def neutralize_reference_delimiters(value: str) -> str:
    """Neutralize chat/reference markup found in untrusted text.

    This preserves the visible evidence while replacing angle brackets of known
    boundary markers with safe lookalikes, so a malicious passage cannot escape
    the reference-data block or forge a system/user/tool role.
    """
    return _UNTRUSTED_MARKUP.sub(
        lambda match: match.group(0).replace("<", "‹").replace(">", "›"),
        value,
    )
