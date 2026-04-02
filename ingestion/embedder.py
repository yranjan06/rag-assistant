"""
Embedding layer using HuggingFace sentence-transformers.
Uses all-MiniLM-L6-v2 — free, fast, and good enough for most RAG use cases.
"""

from langchain_community.embeddings import HuggingFaceEmbeddings
from core.config import EMBEDDING_MODEL


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Return a HuggingFace embedding model instance."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
