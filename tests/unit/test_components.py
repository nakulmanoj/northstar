"""Unit tests for prompts, query rewriting, reranking, evaluation, and tracing."""

from pathlib import Path

from northstar.evaluation.metrics import Evaluator
from northstar.ingestion.parsers import parse
from northstar.ingestion.pipeline import IngestPipeline
from northstar.models import Chunk, DocumentType, RetrievalResult
from northstar.observability.tracing import Tracer
from northstar.prompts.manager import default_prompt_manager
from northstar.rag.query import QueryRewriter
from northstar.rag.reranker import ReRanker


def test_prompt_templates_render():
    system_txt = default_prompt_manager.render("system.j2")
    assert "NorthStar" in system_txt
    assert "[1]" in system_txt

    rag_txt = default_prompt_manager.render(
        "rag_answer.j2",
        query="What is PTO?",
        context=[{"ref": 1, "source": "handbook.txt", "content": "20 days PTO."}],
    )
    assert "What is PTO?" in rag_txt
    assert "[1] Source: handbook.txt" in rag_txt

    rewrite_txt = default_prompt_manager.render("query_rewrite.j2", query="What is PTO?")
    assert "What is PTO?" in rewrite_txt
    assert "optimized_query" in rewrite_txt


def test_query_rewriter_offline_expansion():
    from northstar.config import Settings

    rewriter = QueryRewriter(Settings(google_api_key="", use_mock_providers=True))
    queries = rewriter.rewrite("What is the PTO policy?")
    assert len(queries) >= 2
    assert "What is the PTO policy?" in queries
    assert "PTO" in queries


def test_reranker_scores_relevant_chunk_higher():
    reranker = ReRanker()
    c1 = RetrievalResult(
        chunk=Chunk(content="Quarterly cafeteria menu options include salad.", doc_id="d1"),
        score=0.5,
        source="menu.txt",
    )
    c2 = RetrievalResult(
        chunk=Chunk(content="Training workshop costs $2499.99 for 2 days.", doc_id="d2"),
        score=0.45,
        source="catalog.csv",
    )
    ranked = reranker.rerank("What is the cost of the training workshop?", [c1, c2], top_n=2)
    assert ranked[0].source == "catalog.csv"


def test_evaluator_metrics():
    ev = Evaluator()
    ctx = ["Acme Corp offers 20 days of PTO per year."]
    ans = "Acme Corp offers 20 days of PTO per year [1]."
    assert ev.compute_faithfulness(ans, ctx) == 1.0
    assert ev.compute_answer_relevancy("How many days of PTO?", ans) == 1.0
    assert ev.compute_context_precision("How many days of PTO?", ctx) == 1.0
    assert ev.compute_context_recall("20 days PTO per year", ctx) == 1.0
    assert ev.compute_citation_accuracy([{"ref": 1}], ctx) == 1.0


def test_tracer_records_spans():
    tracer = Tracer()
    with tracer.span("rag.retrieve", trace_id="t-123", attributes={"top_k": 5}) as s:
        s.attributes["hits"] = 3
    spans = tracer.get_trace_spans("t-123")
    assert len(spans) == 1
    assert spans[0].name == "rag.retrieve"
    assert spans[0].status == "ok"
    assert spans[0].attributes["hits"] == 3


def test_parse_markdown_and_html(tmp_path: Path):
    md = tmp_path / "guide.md"
    md.write_text("# Heading\nSome markdown content.", encoding="utf-8")
    md_docs = parse(md)
    assert len(md_docs) == 1
    assert md_docs[0].doc_type == DocumentType.MARKDOWN

    html = tmp_path / "page.html"
    html.write_text("<html><body><h1>Title</h1><p>Enterprise policy.</p></body></html>", "utf-8")
    html_docs = parse(html)
    assert len(html_docs) == 1
    assert html_docs[0].doc_type == DocumentType.HTML
    assert "Enterprise policy" in html_docs[0].content


def test_parse_pdf_and_docx(tmp_path: Path):
    import zipfile

    import pymupdf

    pdf_path = tmp_path / "policy.pdf"
    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page()
    page.insert_text((72, 72), "NorthStar PDF Enterprise Policy")
    pdf_doc.save(pdf_path)
    pdf_doc.close()

    pdf_docs = parse(pdf_path)
    assert len(pdf_docs) == 1
    assert pdf_docs[0].doc_type == DocumentType.PDF
    assert pdf_docs[0].metadata["page"] == 1
    assert "NorthStar PDF Enterprise Policy" in pdf_docs[0].content

    docx_path = tmp_path / "policy.docx"
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p><w:r><w:t>NorthStar DOCX Policy</w:t></w:r></w:p></w:body>"
        "</w:document>"
    )
    with zipfile.ZipFile(docx_path, "w") as zf:
        zf.writestr("word/document.xml", xml)

    docx_docs = parse(docx_path)
    assert len(docx_docs) == 1
    assert docx_docs[0].doc_type == DocumentType.DOCX
    assert "NorthStar DOCX Policy" in docx_docs[0].content


def test_ingest_pipeline_deduplicates_by_source(tmp_path: Path):
    sample = tmp_path / "dedup-doc.txt"
    sample.write_text("First version of enterprise policy.", encoding="utf-8")

    pipeline = IngestPipeline()
    r1 = pipeline.ingest_file(sample)
    count_after_first = pipeline._vectorstore.count()

    sample.write_text("Second version of enterprise policy.", encoding="utf-8")
    r2 = pipeline.ingest_file(sample)
    count_after_second = pipeline._vectorstore.count()

    assert r1["status"] == "indexed"
    assert r2["status"] == "indexed"
    assert count_after_second == count_after_first
    # Clean up test document
    pipeline._vectorstore.delete_by_doc_id(r2["document_id"])
    pipeline._metadata.delete_document(r2["document_id"])
