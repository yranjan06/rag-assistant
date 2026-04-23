"""
Embedding layer using FastEmbed (ONNX).
Uses all-MiniLM-L6-v2 — free, fast, and light.
"""

from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from core.config import EMBEDDING_MODEL


def get_embedding_model() -> FastEmbedEmbeddings:
    """Return a FastEmbed embedding model instance (No PyTorch/LZMA dependencies)."""
    return FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)
