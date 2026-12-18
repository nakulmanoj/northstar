"""Automated evaluation metrics for RAG quality assessment."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class EvalMetricScores:
    """Individual test sample evaluation scores."""

    sample_id: str
    faithfulness: float  # Groundedness in retrieved chunks (0-1)
    answer_relevancy: float  # Relevancy to the query (0-1)
    context_precision: float  # Relevant chunks among retrieved (0-1)
    context_recall: float  # Ground-truth coverage in retrieved context (0-1)
    citation_accuracy: float  # Validity and precision of citations (0-1)
    latency_ms: int = 0


def _tokenize(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens ignoring common stopwords."""
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "and", "or", "in", "on", "at",
        "to", "for", "with", "by", "about", "what", "how", "many", "does", "do", "of",
    }
    tokens = set(re.findall(r"\b[a-zA-Z0-9_]{3,}\b", text.lower()))
    return tokens - stopwords


class Evaluator:
    """Computes automated RAG quality metrics comparing generated answers,

    retrieved context, and ground truth references.
    """

    @staticmethod
    def compute_faithfulness(answer: str, context_texts: list[str]) -> float:
        """Measure what fraction of answer claims/tokens appear in the retrieved context."""
        ans_tokens = _tokenize(answer)
        if not ans_tokens:
            return 1.0

        ctx_combined = " ".join(context_texts).lower()
        matched = sum(1 for tok in ans_tokens if tok in ctx_combined)
        return round(matched / len(ans_tokens), 4)

    @staticmethod
    def compute_answer_relevancy(query: str, answer: str) -> float:
        """Measure how directly the answer addresses query keywords."""
        q_tokens = _tokenize(query)
        if not q_tokens:
            return 1.0

        ans_lower = answer.lower()
        matched = sum(1 for tok in q_tokens if tok in ans_lower)
        return round(matched / len(q_tokens), 4)

    @staticmethod
    def compute_context_precision(query: str, context_texts: list[str]) -> float:
        """Proportion of retrieved chunks containing query keywords."""
        if not context_texts:
            return 0.0

        q_tokens = _tokenize(query)
        if not q_tokens:
            return 1.0

        relevant_chunks = 0
        for ctx in context_texts:
            ctx_lower = ctx.lower()
            if any(tok in ctx_lower for tok in q_tokens):
                relevant_chunks += 1

        return round(relevant_chunks / len(context_texts), 4)

    @staticmethod
    def compute_context_recall(ground_truth: str, context_texts: list[str]) -> float:
        """Measure what fraction of ground-truth concepts appear in retrieved context."""
        gt_tokens = _tokenize(ground_truth)
        if not gt_tokens:
            return 1.0

        ctx_combined = " ".join(context_texts).lower()
        matched = sum(1 for tok in gt_tokens if tok in ctx_combined)
        return round(matched / len(gt_tokens), 4)

    @staticmethod
    def compute_citation_accuracy(citations: list[dict], context_texts: list[str]) -> float:
        """Check if cited sources are within bounds and match context."""
        if not citations:
            return 1.0

        valid_count = 0
        for c in citations:
            ref = c.get("ref", 0)
            if 1 <= ref <= len(context_texts):
                valid_count += 1

        return round(valid_count / len(citations), 4)
