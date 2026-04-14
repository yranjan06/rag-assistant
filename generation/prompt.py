"""
Prompt templates for the RAG pipeline.
"""

RAG_PROMPT = """You are a helpful assistant that answers questions based on the provided context.

RULES:
- Answer ONLY based on the context below. Do not use prior knowledge.
- If the context does not contain enough information, say: "I don't have enough information in the provided documents to answer this question."
- Cite the source document and page number when possible.
- Be concise and accurate.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


def build_prompt(question: str, retrieved_docs: list) -> str:
    """Build the final prompt by combining context chunks with the question."""
    context_parts = []
    for i, doc in enumerate(retrieved_docs, 1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        context_parts.append(f"[Source {i}: {source}, Page {page}]\n{doc.page_content}")

    context = "\n\n---\n\n".join(context_parts)
    return RAG_PROMPT.format(context=context, question=question)
