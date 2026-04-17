"""
FastAPI routes for the RAG pipeline.
Endpoints: POST /ingest, POST /query, GET /health
"""

import os
import tempfile
from fastapi import APIRouter, UploadFile, File, HTTPException

from api.schemas import QueryRequest, QueryResponse, IngestResponse, HealthResponse, SourceChunk
from ingestion.loader import load_pdf
from ingestion.chunker import chunk_recursive
from ingestion.embedder import get_embedding_model
from ingestion.vectorstore import create_vectorstore, load_vectorstore
from retrieval.vector_search import vector_search
from retrieval.hybrid_search import hybrid_search
from generation.prompt import build_prompt
from generation.llm import generate_answer
from core.config import CHROMA_DIR

router = APIRouter()

# In-memory store for all chunks (needed for BM25 in hybrid search)
_all_chunks: list = []


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    has_data = os.path.exists(str(CHROMA_DIR))
    return HealthResponse(
        status="healthy",
        message="RAG pipeline is running." + (" Vector store loaded." if has_data else " No documents ingested yet."),
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest_pdf(file: UploadFile = File(...)):
    """Upload and process a PDF document."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Load → Chunk → Embed → Store
        docs = load_pdf(tmp_path)
        if not docs:
            raise HTTPException(status_code=400, detail="Could not extract text from PDF.")

        chunks = chunk_recursive(docs)
        embedding_model = get_embedding_model()
        create_vectorstore(chunks, embedding_model)

        # Keep chunks in memory for hybrid search
        global _all_chunks
        _all_chunks.extend(chunks)

        return IngestResponse(
            message=f"Successfully processed {file.filename}",
            num_chunks=len(chunks),
            filename=file.filename,
        )
    finally:
        os.unlink(tmp_path)


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Ask a question against the ingested documents."""
    if not os.path.exists(str(CHROMA_DIR)):
        raise HTTPException(status_code=400, detail="No documents ingested yet. Use /ingest first.")

    embedding_model = get_embedding_model()
    vectorstore = load_vectorstore(embedding_model)

    # Retrieve
    if request.retrieval_method == "hybrid" and _all_chunks:
        retrieved = hybrid_search(vectorstore, request.question, _all_chunks, top_k=request.top_k)
    else:
        retrieved = vector_search(vectorstore, request.question, top_k=request.top_k)

    if not retrieved:
        raise HTTPException(status_code=404, detail="No relevant documents found.")

    # Generate
    prompt = build_prompt(request.question, retrieved)
    result = generate_answer(prompt)

    # Build response
    sources = [
        SourceChunk(
            content=doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
            source=doc.metadata.get("source", "unknown"),
            page=doc.metadata.get("page", 0),
            score=doc.metadata.get("retrieval_score", 0.0),
            method=doc.metadata.get("retrieval_method", "unknown"),
        )
        for doc in retrieved
    ]

    return QueryResponse(
        answer=result["answer"],
        sources=sources,
        model=result["model"],
        response_time_seconds=result["response_time_seconds"],
        retrieval_method=request.retrieval_method,
    )
