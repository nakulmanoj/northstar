"""Unit tests for multi-format document parsers."""

from pathlib import Path

import pytest

from northstar.ingestion.parsers import detect_type, parse
from northstar.models import DocumentType


def test_detect_type():
    assert detect_type(Path("sample.pdf")) == DocumentType.PDF
    assert detect_type(Path("doc.docx")) == DocumentType.DOCX
    assert detect_type(Path("index.html")) == DocumentType.HTML
    assert detect_type(Path("data.csv")) == DocumentType.CSV
    assert detect_type(Path("file.json")) == DocumentType.JSON
    assert detect_type(Path("notes.md")) == DocumentType.MARKDOWN
    assert detect_type(Path("readme.txt")) == DocumentType.TXT

    with pytest.raises(ValueError):
        detect_type(Path("unknown.xyz"))


def test_parse_txt(tmp_path: Path):
    sample = tmp_path / "sample.txt"
    sample.write_text("Hello NorthStar Enterprise!", encoding="utf-8")

    docs = parse(sample)
    assert len(docs) == 1
    assert docs[0].content == "Hello NorthStar Enterprise!"
    assert docs[0].doc_type == DocumentType.TXT
    assert docs[0].source == "sample.txt"


def test_parse_csv(tmp_path: Path):
    sample = tmp_path / "catalog.csv"
    sample.write_text("Product,Price\nItemA,10\nItemB,20", encoding="utf-8")

    docs = parse(sample)
    assert len(docs) == 2
    assert "ItemA" in docs[0].content
    assert docs[0].doc_type == DocumentType.CSV


def test_parse_json(tmp_path: Path):
    sample = tmp_path / "faq.json"
    sample.write_text('[{"q": "How to login?", "a": "Use SSO"}]', encoding="utf-8")

    docs = parse(sample)
    assert len(docs) == 1
    assert "Use SSO" in docs[0].content
    assert docs[0].doc_type == DocumentType.JSON
