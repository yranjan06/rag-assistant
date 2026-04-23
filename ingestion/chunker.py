"""
Three chunking strategies for comparison.

1. Fixed-size (512 tokens) — simple baseline
2. Recursive character splitting — LangChain default, respects sentence boundaries
3. Semantic chunking — groups semantically similar sentences together

Trade-offs documented in README.
"""

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)


def chunk_fixed(docs: list[Document], chunk_size: int = 512, overlap: int = 50) -> list[Document]:
    """
    Fixed-size token-based chunking.
    + Simple, predictable chunk sizes
    - May split mid-sentence or mid-idea
    """
    splitter = TokenTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
        chunk.metadata["chunking_strategy"] = "fixed"
    return chunks


def chunk_recursive(docs: list[Document], chunk_size: int = 512, overlap: int = 50) -> list[Document]:
    """
    Recursive character splitting — tries to split on paragraphs, then sentences, then words.
    + Respects natural text boundaries
    - Chunk sizes can vary
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
        chunk.metadata["chunking_strategy"] = "recursive"
    return chunks


def chunk_semantic(docs: list[Document], embedding_model=None) -> list[Document]:
    """
    Semantic chunking — groups sentences by embedding similarity.
    + Chunks are semantically coherent
    - Slower (requires embedding computation per sentence)
    - Chunk sizes are unpredictable

    Falls back to recursive if embeddings not available.
    """
    try:
        from langchain_experimental.text_splitter import SemanticChunker

        if embedding_model is None:
            from core.config import EMBEDDING_MODEL
            from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
            embedding_model = FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)

        splitter = SemanticChunker(
            embeddings=embedding_model,
            breakpoint_threshold_type="percentile",
        )

        # SemanticChunker works on raw text, so we combine and re-split
        all_chunks = []
        for doc in docs:
            texts = splitter.split_text(doc.page_content)
            for i, text in enumerate(texts):
                all_chunks.append(Document(
                    page_content=text,
                    metadata={
                        **doc.metadata,
                        "chunk_id": i,
                        "chunking_strategy": "semantic",
                    }
                ))
        return all_chunks

    except ImportError:
        print("Warning: langchain_experimental not installed. Falling back to recursive chunking.")
        return chunk_recursive(docs)


CHUNKING_STRATEGIES = {
    "fixed": chunk_fixed,
    "recursive": chunk_recursive,
    "semantic": chunk_semantic,
}
