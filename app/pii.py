"""PII redaction applied before indexing and before answering.

This is a defence-in-depth demo layer for synthetic data, not a certified
de-identification system. Patterns cover the identifiers most likely to be
pasted into a demo by accident: emails, phone numbers, card-like numbers,
SSN-like numbers, and labelled medical-record / member IDs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[EMAIL]"),
    ("card", re.compile(r"\b(?:\d[ -]?){13,16}\b"), "[CARD]"),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (
        "labelled_id",
        re.compile(
            r"\b(?:MRN|medical record(?: number)?|member id|patient id|policy(?: number)?)"
            r"\s*[:#]?\s*[A-Za-z0-9-]{4,}\b",
            re.IGNORECASE,
        ),
        "[ID]",
    ),
    (
        "phone",
        re.compile(r"(?:\+\d{1,3}[ -]?)?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}\b"),
        "[PHONE]",
    ),
    ("phone", re.compile(r"\b[6-9]\d{9}\b"), "[PHONE]"),  # Indian mobile
]


@dataclass
class RedactionResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def redact_pii(text: str) -> RedactionResult:
    """Replace likely identifiers with placeholders; report what was removed."""
    counts: dict[str, int] = {}
    redacted = text
    for label, pattern, placeholder in _PATTERNS:
        redacted, n = pattern.subn(placeholder, redacted)
        if n:
            counts[label] = counts.get(label, 0) + n
    return RedactionResult(text=redacted, counts=counts)
