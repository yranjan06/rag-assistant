"""
Pure vector similarity search using ChromaDB.
Uses cosine similarity on embeddings to find the most relevant chunks.
"""

from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from core.config import TOP_K


def vector_search(vectorstore: Chroma, query: str, top_k: int = TOP_K) -> list[Document]:
    """
    Retrieve documents using pure vector cosine similarity.
    Returns top_k most similar chunks with scores.
    """
    results = vectorstore.similarity_search_with_score(query, k=top_k)

    docs = []
    for doc, score in results:
        doc.metadata["retrieval_score"] = round(float(score), 4)
        doc.metadata["retrieval_method"] = "vector"
        docs.append(doc)

    return docs
