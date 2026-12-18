"""Output guardrails: hallucination detection, toxicity filtering, secret leakage prevention."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from northstar.rag.citations import Citation

logger = logging.getLogger(__name__)


@dataclass
class OutputGuardResult:
    """Outcome of running output guardrails."""

    is_safe: bool
    sanitized_answer: str
    reasons: list[str] = field(default_factory=list)
    hallucination_flag: bool = False


class OutputGuard:
    """Validates and sanitizes generated answers before returning to the user."""

    _SECRET_PATTERNS = [
        re.compile(r"AIzaSy[A-Za-z0-9_-]{33}"),  # Google API key
        re.compile(r"sk-[A-Za-z0-9]{32,}"),       # General secret key pattern
        re.compile(r"bearer\s+[A-Za-z0-9._~+/-]+=*", re.I),
    ]

    _TOXICITY_PATTERNS = [
        re.compile(r"\b(hate\s+speech|kill\s+yourself|violent\s+threat)\b", re.I),
    ]

    def __init__(self, min_grounding_score: float = 0.5) -> None:
        self.min_grounding_score = min_grounding_score

    def check(
        self,
        answer: str,
        citations: list[Citation],
        grounding_score: float,
    ) -> OutputGuardResult:
        """Run all output checks on answer."""
        reasons: list[str] = []
        sanitized = answer
        hallucination_flag = False

        # 1. Secret / Credential Leakage Prevention
        for pattern in self._SECRET_PATTERNS:
            if pattern.search(sanitized):
                sanitized = pattern.sub("[REDACTED_CREDENTIAL]", sanitized)
                reasons.append("Credential or key pattern masked in output")

        # 2. Toxicity Check
        for pattern in self._TOXICITY_PATTERNS:
            if pattern.search(sanitized):
                return OutputGuardResult(
                    is_safe=False,
                    sanitized_answer="I cannot provide a response that violates safety policies.",
                    reasons=["Content flagged by toxicity filter"],
                )

        # 3. Hallucination / Grounding Threshold Check
        # If citations were expected and grounding score is below threshold, flag it
        if grounding_score < self.min_grounding_score and "cannot find" not in answer.lower():
            hallucination_flag = True
            reasons.append(
                f"Low grounding score ({grounding_score:.2f} < {self.min_grounding_score:.2f})"
            )

        return OutputGuardResult(
            is_safe=True,
            sanitized_answer=sanitized,
            reasons=reasons,
            hallucination_flag=hallucination_flag,
        )
