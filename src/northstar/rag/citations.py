"""Citation grounding, extraction, and verification."""

from __future__ import annotations

import re
from dataclasses import dataclass

from northstar.models import RetrievalResult


@dataclass
class Citation:
    """A citation mapping from an answer reference to a source chunk."""

    ref: int
    source: str
    page: int | None = None
    section: str | None = None
    snippet: str = ""
    score: float = 0.0


@dataclass
class GroundingResult:
    """Verification results for citation grounding."""

    citations: list[Citation]
    grounding_score: float  # 0.0 to 1.0 (proportion of valid citations)
    orphan_refs: list[int]
    is_grounded: bool
    cleaned_answer: str


class CitationEngine:
    """Extracts, maps, and verifies citations between LLM responses and source chunks."""

    _CITATION_REGEX = re.compile(r"\[(\d+)\]")

    def format_context_for_prompt(
        self, results: list[RetrievalResult]
    ) -> list[dict]:
        """Convert retrieval results into numbered context dicts for prompt rendering."""
        context_items = []
        for idx, res in enumerate(results, start=1):
            context_items.append(
                {
                    "ref": idx,
                    "source": res.source or "Document",
                    "page": res.page,
                    "section": res.section,
                    "content": res.chunk.content.strip(),
                    "score": round(res.score, 4),
                }
            )
        return context_items

    def extract_and_verify(
        self,
        answer: str,
        results: list[RetrievalResult],
        max_snippet_chars: int = 240,
    ) -> GroundingResult:
        """Extract citations from answer and verify them against retrieved context.

        Args:
            answer: Raw LLM output containing [1], [2], etc.
            results: List of RetrievalResult used to build context.
            max_snippet_chars: Length limit for citation snippet.

        Returns:
            GroundingResult with valid citations, orphan references, and score.
        """
        cited_indices = [int(m) for m in self._CITATION_REGEX.findall(answer)]
        unique_cited = sorted(set(cited_indices))

        num_chunks = len(results)
        valid_citations: list[Citation] = []
        orphan_refs: list[int] = []

        for ref in unique_cited:
            if 1 <= ref <= num_chunks:
                res = results[ref - 1]
                content = res.chunk.content.strip()
                snippet = (
                    content[:max_snippet_chars] + "..."
                    if len(content) > max_snippet_chars
                    else content
                )
                valid_citations.append(
                    Citation(
                        ref=ref,
                        source=res.source or "Document",
                        page=res.page,
                        section=res.section,
                        snippet=snippet,
                        score=round(res.score, 4),
                    )
                )
            else:
                orphan_refs.append(ref)

        # Compute grounding score
        if not unique_cited:
            grounding_score = 1.0 if not results else 0.5  # No claims made or direct statement
            is_grounded = True
        else:
            grounding_score = len(valid_citations) / len(unique_cited)
            is_grounded = len(orphan_refs) == 0

        # Optional: remove invalid orphan refs from answer
        cleaned_answer = answer
        for bad_ref in orphan_refs:
            cleaned_answer = cleaned_answer.replace(f"[{bad_ref}]", "")

        return GroundingResult(
            citations=valid_citations,
            grounding_score=round(grounding_score, 2),
            orphan_refs=orphan_refs,
            is_grounded=is_grounded,
            cleaned_answer=cleaned_answer.strip(),
        )
