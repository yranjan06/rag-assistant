"""
Hybrid retrieval: Vector similarity + BM25 keyword search.

Combines semantic understanding (vector) with exact keyword matching (BM25)
using weighted score fusion. Alpha controls the balance:
  alpha=1.0 → pure vector search
  alpha=0.0 → pure BM25 search
  alpha=0.5 → equal weight (default)

Production note: Hybrid retrieval reduces hallucination by grounding
answers in both semantic and lexical relevance.
"""

import numpy as np
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from rank_bm25 import BM25Okapi
from core.config import TOP_K, HYBRID_ALPHA


def hybrid_search(
    vectorstore: Chroma,
    query: str,
    all_chunks: list[Document],
    top_k: int = TOP_K,
    alpha: float = HYBRID_ALPHA,
) -> list[Document]:
    """
    Hybrid retrieval combining vector cosine similarity and BM25 scores.
    Uses min-max normalization + weighted fusion (NirDiamant pattern).
    """
    # --- Vector search ---
    vector_results = vectorstore.similarity_search_with_score(query, k=len(all_chunks))
    vector_map = {}
    for doc, score in vector_results:
        # Chroma returns L2 distance — lower is better
        key = doc.page_content[:100]
        vector_map[key] = float(score)

    # --- BM25 search ---
    tokenized_corpus = [doc.page_content.lower().split() for doc in all_chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(query.lower().split())

    # --- Normalize scores ---
    # Vector: convert L2 distance to similarity (invert)
    v_scores = np.array([vector_map.get(doc.page_content[:100], 0.0) for doc in all_chunks])
    epsilon = 1e-8

    if np.max(v_scores) - np.min(v_scores) > epsilon:
        # Invert: lower L2 distance = higher similarity
        v_norm = 1 - (v_scores - np.min(v_scores)) / (np.max(v_scores) - np.min(v_scores) + epsilon)
    else:
        v_norm = np.ones_like(v_scores)

    if np.max(bm25_scores) - np.min(bm25_scores) > epsilon:
        bm25_norm = (bm25_scores - np.min(bm25_scores)) / (np.max(bm25_scores) - np.min(bm25_scores) + epsilon)
    else:
        bm25_norm = np.zeros_like(bm25_scores)

    # --- Weighted fusion ---
    combined = alpha * v_norm + (1 - alpha) * bm25_norm

    # --- Rank and return top_k ---
    top_indices = np.argsort(combined)[::-1][:top_k]

    results = []
    for idx in top_indices:
        doc = all_chunks[idx].copy()
        doc.metadata["retrieval_score"] = round(float(combined[idx]), 4)
        doc.metadata["vector_score"] = round(float(v_norm[idx]), 4)
        doc.metadata["bm25_score"] = round(float(bm25_norm[idx]), 4)
        doc.metadata["retrieval_method"] = "hybrid"
        results.append(doc)

    return results
