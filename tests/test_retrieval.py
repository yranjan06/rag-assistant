"""Tests for retrieval module."""

import pytest
from langchain_core.documents import Document


def test_chunk_fixed():
    """Test fixed-size chunking produces chunks."""
    from ingestion.chunker import chunk_fixed

    docs = [Document(page_content="Hello world. " * 200, metadata={"source": "test.pdf", "page": 1})]
    chunks = chunk_fixed(docs, chunk_size=100, overlap=10)
    assert len(chunks) > 1
    assert all(c.metadata["chunking_strategy"] == "fixed" for c in chunks)


def test_chunk_recursive():
    """Test recursive chunking respects separators."""
    from ingestion.chunker import chunk_recursive

    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph with more content here."
    docs = [Document(page_content=text, metadata={"source": "test.pdf", "page": 1})]
    chunks = chunk_recursive(docs, chunk_size=50, overlap=5)
    assert len(chunks) >= 1
    assert all(c.metadata["chunking_strategy"] == "recursive" for c in chunks)


def test_build_prompt():
    """Test prompt building includes context and question."""
    from generation.prompt import build_prompt

    docs = [
        Document(page_content="RAG combines retrieval with generation.", metadata={"source": "paper.pdf", "page": 1}),
    ]
    prompt = build_prompt("What is RAG?", docs)
    assert "What is RAG?" in prompt
    assert "RAG combines retrieval" in prompt
    assert "paper.pdf" in prompt


def test_hybrid_search_scoring():
    """Test that hybrid search returns scored results."""
    import numpy as np
    from rank_bm25 import BM25Okapi

    corpus = ["machine learning is great", "deep learning uses neural networks", "RAG retrieves documents"]
    tokenized = [doc.split() for doc in corpus]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores("machine learning".split())

    assert len(scores) == 3
    assert scores[0] > scores[2]  # "machine learning" doc should score highest


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
