"""
ChromaDB vector store operations.
Handles creating, loading, and querying the vector database.
"""

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from core.config import CHROMA_DIR


def create_vectorstore(chunks: list[Document], embedding_model, collection_name: str = "rag_docs") -> Chroma:
    """Create a new ChromaDB vectorstore from document chunks."""
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=str(CHROMA_DIR),
        collection_name=collection_name,
    )
    return vectorstore


def load_vectorstore(embedding_model, collection_name: str = "rag_docs") -> Chroma:
    """Load an existing ChromaDB vectorstore."""
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embedding_model,
        collection_name=collection_name,
    )


def delete_vectorstore(collection_name: str = "rag_docs"):
    """Delete all data from the vectorstore."""
    import shutil
    import os
    if os.path.exists(str(CHROMA_DIR)):
        shutil.rmtree(str(CHROMA_DIR))
