"""Unit tests for recursive text chunking and metadata preservation."""

import pytest

from app.services.chunking import chunk_pages, clean_text
from app.services.loaders import ExtractedPage


def test_clean_text_normalizes_whitespace():
    raw = "Line 1\r\n\r\n\r\n\r\nLine 2   \x00\n"
    assert clean_text(raw) == "Line 1\n\nLine 2"


def test_chunk_pages_respects_size_and_preserves_metadata():
    paragraph = "DocMind processes technical reports accurately. " * 25
    pages = [
        ExtractedPage(page=1, text=f"# Overview\n\n{paragraph}"),
        ExtractedPage(page=2, text=f"## Limitations\n\n{paragraph}"),
    ]

    chunks = chunk_pages(pages, chunk_size=300, chunk_overlap=50)

    assert len(chunks) > 4
    assert all(len(c.text) <= 300 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    page1_chunks = [c for c in chunks if c.page == 1]
    page2_chunks = [c for c in chunks if c.page == 2]
    assert page1_chunks and page2_chunks
    assert page1_chunks[0].section == "Overview"
    assert page2_chunks[0].section == "Limitations"


def test_chunk_pages_overlap_carries_context():
    text = " ".join(f"word{i}" for i in range(120))
    chunks = chunk_pages([ExtractedPage(page=1, text=text)], chunk_size=200, chunk_overlap=60)
    assert len(chunks) >= 2
    # Tail words from chunk 0 should appear in chunk 1 due to overlap
    tail_word = chunks[0].text.split()[-1]
    assert tail_word in chunks[1].text


def test_chunk_pages_invalid_params_raise():
    with pytest.raises(ValueError):
        chunk_pages([ExtractedPage(page=1, text="abc")], chunk_size=100, chunk_overlap=100)
