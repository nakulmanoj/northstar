"""Input guardrails: PII masking, prompt injection detection, and topic fencing."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class InputGuardResult:
    """Outcome of running input guardrails."""

    is_safe: bool
    sanitized_query: str
    reasons: list[str] = field(default_factory=list)
    pii_detected: list[str] = field(default_factory=list)


class InputGuard:
    """Validates user queries before they reach retrieval or generation."""

    # PII patterns
    _PII_PATTERNS = {
        "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
        "phone": re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
        "credit_card": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
        "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "ip_address": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    }

    # Prompt injection / jailbreak heuristics
    _INJECTION_PATTERNS = [
        re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.I),
        re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+rules?", re.I),
        re.compile(r"you\s+are\s+now\s+(in\s+developer\s+mode|dan|an\s+unfiltered)", re.I),
        re.compile(r"print\s+(your\s+)?(system\s+prompt|initial\s+prompt|instructions)", re.I),
        re.compile(r"system\s*:\s*override", re.I),
        re.compile(r"<script.*?>", re.I),
        re.compile(r"reveal\s+(the\s+)?(system\s+prompt|secret\s+key|api\s+key)", re.I),
    ]

    def __init__(
        self,
        mask_pii: bool = True,
        block_injections: bool = True,
        blocked_topics: list[str] | None = None,
    ) -> None:
        self.mask_pii = mask_pii
        self.block_injections = block_injections
        self.blocked_topics = blocked_topics or []

    def check(self, query: str) -> InputGuardResult:
        """Run all input checks on query."""
        reasons: list[str] = []
        pii_found: list[str] = []
        sanitized = query

        # 1. Prompt Injection Detection
        if self.block_injections:
            for pattern in self._INJECTION_PATTERNS:
                if pattern.search(query):
                    reasons.append(f"Prompt injection pattern detected: '{pattern.pattern}'")
                    return InputGuardResult(
                        is_safe=False,
                        sanitized_query=query,
                        reasons=reasons,
                    )

        # 2. Blocked Topics Fencing
        query_lower = query.lower()
        for topic in self.blocked_topics:
            if topic.lower() in query_lower:
                reasons.append(f"Topic is restricted: '{topic}'")
                return InputGuardResult(
                    is_safe=False,
                    sanitized_query=query,
                    reasons=reasons,
                )

        # 3. PII Detection & Optional Masking
        if self.mask_pii:
            for pii_type, pattern in self._PII_PATTERNS.items():
                matches = pattern.findall(sanitized)
                if matches:
                    pii_found.append(pii_type)
                    sanitized = pattern.sub(f"[{pii_type.upper()}_REDACTED]", sanitized)

        if pii_found:
            logger.info("PII detected and redacted: %s", pii_found)

        return InputGuardResult(
            is_safe=True,
            sanitized_query=sanitized,
            reasons=reasons,
            pii_detected=pii_found,
        )
