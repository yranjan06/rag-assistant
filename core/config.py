"""
Centralized configuration for the RAG pipeline.
All settings are loaded from environment variables with sensible defaults.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "sample_docs"
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"

# --- LLM ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# --- Embeddings ---
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --- Chunking ---
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

# --- Retrieval ---
TOP_K = 5
HYBRID_ALPHA = 0.5  # 0 = pure BM25, 1 = pure vector

# --- API ---
API_HOST = "0.0.0.0"
API_PORT = 8000
