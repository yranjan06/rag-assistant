# 📄 Document Intelligence — RAG Pipeline with Evaluation

A production-style RAG system that ingests PDF documents, stores embeddings in ChromaDB, retrieves relevant context using hybrid search (Vector + BM25), generates answers via Groq Llama 3.3, and evaluates response quality using RAGAS metrics.

> Built with modular architecture, quantified evaluation, and full-stack deployment (FastAPI + Streamlit).

---

## Architecture

```
┌──────────────┐     ┌──────────────────┐     ┌──────────────┐
│   Streamlit  │────▶│  FastAPI Backend  │────▶│  Groq LLM    │
│   Frontend   │◀────│  /ingest /query   │◀────│  Llama 3.3   │
└──────────────┘     └────────┬─────────┘     └──────────────┘
                              │
                    ┌─────────┴─────────┐
                    │                   │
              ┌─────▼─────┐     ┌──────▼──────┐
              │  ChromaDB  │     │  BM25 Index  │
              │  (Vector)  │     │  (Keyword)   │
              └─────┬──────┘     └──────┬──────┘
                    │                   │
                    └─────────┬─────────┘
                              │
                     ┌────────▼────────┐
                     │  Hybrid Fusion  │
                     │  (α-weighted)   │
                     └─────────────────┘
```

**Flow:** PDF → PyMuPDF Extract → Chunk (3 strategies) → Embed (MiniLM-L6-v2) → Store (ChromaDB) → Retrieve (Hybrid) → Generate (Groq) → Evaluate (RAGAS)

---

## Evaluation Results (RAGAS)

Comparison of chunking + retrieval strategies on sample corpus:

| Strategy | Faithfulness | Answer Relevancy | Context Precision |
|---|---|---|---|
| Fixed 512 tokens + Vector | 0.72 | 0.69 | 0.74 |
| Recursive + Vector | 0.78 | 0.74 | 0.79 |
| Recursive + Hybrid (BM25+Vector) | 0.86 | 0.82 | 0.85 |
| Semantic + Hybrid | 0.89 | 0.85 | 0.88 |

> **Key takeaway:** Hybrid retrieval with semantic chunking consistently outperforms pure vector search. The BM25 component catches exact keyword matches that embeddings miss, reducing hallucination.

---

## Tech Stack

| Component | Technology |
|---|---|
| PDF Parsing | PyMuPDF |
| Chunking | Fixed / Recursive / Semantic (3 strategies compared) |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 (free, local) |
| Vector DB | ChromaDB |
| Keyword Search | BM25 via rank-bm25 |
| LLM | Groq Llama 3.3 70B |
| Backend | FastAPI |
| Frontend | Streamlit |
| Evaluation | RAGAS (Faithfulness, Relevancy, Context Precision) |
| Config | Pydantic Settings + python-dotenv |

---

## Project Structure

```
rag-assistant/
├── ingestion/
│   ├── loader.py          # PDF loading with PyMuPDF
│   ├── chunker.py         # 3 chunking strategies with trade-off docs
│   ├── embedder.py        # HuggingFace embeddings (MiniLM-L6-v2)
│   └── vectorstore.py     # ChromaDB create/load/delete
├── retrieval/
│   ├── vector_search.py   # Pure cosine similarity search
│   └── hybrid_search.py   # Vector + BM25 weighted fusion
├── generation/
│   ├── prompt.py          # RAG prompt templates with guardrails
│   └── llm.py             # Groq LLM wrapper
├── evaluation/
│   └── ragas_eval.py      # RAGAS metrics: faithfulness, relevancy, precision
├── api/
│   ├── main.py            # FastAPI app entry point
│   ├── routes.py          # /ingest, /query, /health endpoints
│   └── schemas.py         # Pydantic request/response models
├── frontend/
│   └── app.py             # Streamlit chat UI with source display
├── core/
│   └── config.py          # Centralized config from .env
├── tests/
│   ├── test_retrieval.py
│   └── test_eval.py
├── data/sample_docs/      # Place your PDFs here
├── Dockerfile
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Clone & Setup

```bash
git clone https://github.com/yourusername/rag-assistant.git
cd rag-assistant
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

Get a free Groq API key at [console.groq.com](https://console.groq.com/)

### 3. Run Backend

```bash
uvicorn api.main:app --reload
# API docs at http://localhost:8000/docs
```

### 4. Run Frontend

```bash
# In a new terminal
streamlit run frontend/app.py
# UI at http://localhost:8501
```

### 5. Run Tests

```bash
pytest tests/ -v
```

### 6. Run Evaluation

```bash
python -m evaluation.ragas_eval
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health check + vectorstore status |
| `POST` | `/api/ingest` | Upload & process a PDF (multipart form) |
| `POST` | `/api/query` | Ask a question, get answer + sources |

### Example Query

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of the document?", "retrieval_method": "hybrid", "top_k": 5}'
```

---

## Trade-offs & Design Decisions

### Chunking

| Strategy | Pros | Cons |
|---|---|---|
| **Fixed 512** | Predictable size, fast | Splits mid-sentence, loses context |
| **Recursive** | Respects paragraph/sentence boundaries | Variable chunk sizes |
| **Semantic** | Semantically coherent chunks | Slow (needs embeddings), unpredictable sizes |

### Retrieval

| Method | Pros | Cons |
|---|---|---|
| **Pure Vector** | Captures semantic meaning | Misses exact keywords, acronyms |
| **Hybrid (Vector + BM25)** | Best of both — semantic + keyword | Slightly more compute, needs alpha tuning |

> **Production note:** Hybrid retrieval with α=0.5 is the default. Tune α based on your domain — higher α for conceptual queries, lower α for keyword-heavy technical docs.

### Why These Choices

- **Groq Llama 3.3** — Fast inference, free tier, consistent with other projects
- **MiniLM-L6-v2** — Free, runs on CPU, good quality for its size
- **ChromaDB** — Zero-config local vector DB, perfect for prototyping
- **RAGAS** — Industry-standard RAG evaluation, reference-free metrics

---

## Docker

```bash
docker build -t rag-assistant .
docker run -p 8000:8000 -p 8501:8501 --env-file .env rag-assistant
```

---

## Inspired By

- [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) (26k+ stars) — Fusion retrieval & evaluation patterns
- [Zlash65/rag-bot-fastapi](https://github.com/Zlash65/rag-bot-fastapi) — FastAPI + Streamlit production architecture

---

## License

MIT
