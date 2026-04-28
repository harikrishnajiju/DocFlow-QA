import pytest
from ingestion.chunker import chunk_by_tokens, chunk_recursive

def test_chunk_recursive():
    text = "This is a test. It has multiple sentences. We want to see if it chunks correctly."
    chunks = chunk_recursive(text, chunk_size=20, overlap=5)
    assert len(chunks) > 0
    assert all(isinstance(c, str) for c in chunks)

def test_chunk_by_tokens():
    text = "This is a test sentence for token chunking."
    # Token chunking with small size
    chunks = chunk_by_tokens(text, chunk_size=5, overlap=0)
    assert len(chunks) > 0
    # The reconstruction should roughly match the original text
    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")
