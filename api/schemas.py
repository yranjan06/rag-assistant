"""Pydantic schemas for API request/response validation."""

from pydantic import BaseModel


class QueryRequest(BaseModel):
    question: str
    retrieval_method: str = "hybrid"  # "vector" or "hybrid"
    top_k: int = 5


class SourceChunk(BaseModel):
    content: str
    source: str
    page: int
    score: float
    method: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    model: str
    response_time_seconds: float
    retrieval_method: str


class IngestResponse(BaseModel):
    message: str
    num_chunks: int
    filename: str


class HealthResponse(BaseModel):
    status: str
    message: str
