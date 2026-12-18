"""Unit tests for citation grounding and verification engine."""

from northstar.models import Chunk, RetrievalResult
from northstar.rag.citations import CitationEngine


def test_citation_engine_grounding():
    engine = CitationEngine()
    chunks = [
        RetrievalResult(
            chunk=Chunk(content="Remote work is allowed up to 3 days per week.", doc_id="d1"),
            score=0.95,
            source="handbook.txt",
            page=2,
        ),
        RetrievalResult(
            chunk=Chunk(content="PTO is 20 days per calendar year.", doc_id="d1"),
            score=0.90,
            source="handbook.txt",
            page=3,
        ),
    ]

    answer = "Employees can work remotely 3 days weekly [1] and receive 20 days PTO [2]."
    res = engine.extract_and_verify(answer, chunks)

    assert res.is_grounded
    assert res.grounding_score == 1.0
    assert len(res.citations) == 2
    assert res.citations[0].ref == 1
    assert res.citations[0].source == "handbook.txt"
    assert res.citations[1].ref == 2


def test_citation_engine_orphan_stripping():
    engine = CitationEngine()
    chunks = [
        RetrievalResult(
            chunk=Chunk(content="Remote work is permitted.", doc_id="d1"),
            score=0.9,
            source="handbook.txt",
        )
    ]

    # [9] is out of bounds (only 1 chunk available)
    answer = "Remote work is permitted [1] but travel requires approval [9]."
    res = engine.extract_and_verify(answer, chunks)

    assert not res.is_grounded
    assert 9 in res.orphan_refs
    assert "[9]" not in res.cleaned_answer
    assert "[1]" in res.cleaned_answer
