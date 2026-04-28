You are an expert Python engineer specialising in LLM infrastructure, 
RAG systems, and cloud-native deployment. I want you to build a 
production-grade project called "DocFlow QA" — a Scalable Intelligent 
Document Question-Answering Pipeline.

Read this entire implementation plan before writing a single line of 
code. Then implement it fully, module by module, in the order specified.

═══════════════════════════════════════════════
PROJECT OVERVIEW
═══════════════════════════════════════════════

DocFlow QA is an end-to-end document ingestion and question-answering 
system that:

- Accepts PDF uploads via a REST API
- Chunks documents intelligently
- Generates embeddings using sentence-transformers locally 
  (no external API calls for embeddings)
- Stores vectors in a FAISS index
- Answers natural language questions using LangChain RetrievalQA 
  backed by an LLM (OpenAI GPT-4o via API, with Ollama fallback)
- Logs every query, retrieved chunks, answer, latency, and token 
  count to SQLite for analytics
- Benchmarks retrieval quality across two chunk sizes (256 and 512 
  tokens) and reports Ragas metrics
- Exposes everything through a clean FastAPI REST API
- Is fully deployable to Railway from day one

═══════════════════════════════════════════════
DEVELOPMENT ENVIRONMENT
═══════════════════════════════════════════════

Machine: MacBook Air M4 (Apple Silicon, arm64)
Python: 3.11 (use pyenv if needed)
Package manager: pip with requirements.txt
IDE: AI IDE (Cursor or similar)
Local deployment: uvicorn
Cloud deployment: Railway
Vector store: FAISS (faiss-cpu, not faiss-gpu)
Embeddings: sentence-transformers locally 
            (model: all-MiniLM-L6-v2)
            No GPU required — M4 CPU is sufficient
LLM: OpenAI GPT-4o as primary (via OPENAI_API_KEY env var)
     Ollama with Llama 3 as fallback (localhost:11434)
Do NOT use any package that requires CUDA or GPU.
Do NOT use Vertex AI or GCP — this is a local-first build.

═══════════════════════════════════════════════
PROJECT STRUCTURE
═══════════════════════════════════════════════

Create exactly this folder structure. Do not deviate:

docflow-qa/
├── main.py                  # FastAPI app entry point
├── requirements.txt         # All dependencies pinned
├── .env.example             # Environment variable template
├── .env                     # Local secrets (gitignored)
├── .gitignore
├── Dockerfile               # Railway deployment
├── railway.toml             # Railway config
├── README.md                # Full documentation
│
├── api/
│   ├── __init__.py
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── ingest.py        # PDF upload and ingestion endpoints
│   │   ├── query.py         # Question answering endpoints
│   │   ├── benchmark.py     # Benchmarking endpoints
│   │   └── health.py        # Health check endpoint
│   └── middleware.py        # API key auth middleware
│
├── ingestion/
│   ├── __init__.py
│   ├── pdf_loader.py        # PDF reading and text extraction
│   ├── chunker.py           # Text chunking strategies
│   └── embedder.py          # Embedding generation
│
├── retrieval/
│   ├── __init__.py
│   ├── vector_store.py      # FAISS index management
│   └── retriever.py         # Retrieval logic
│
├── qa/
│   ├── __init__.py
│   ├── chain.py             # LangChain RetrievalQA chain
│   ├── llm_client.py        # OpenAI + Ollama client with fallback
│   └── prompt_templates.py  # System and QA prompt templates
│
├── evaluation/
│   ├── __init__.py
│   ├── ragas_eval.py        # Ragas evaluation runner
│   └── benchmark_runner.py  # Chunk size benchmark orchestrator
│
├── storage/
│   ├── __init__.py
│   ├── database.py          # SQLAlchemy async SQLite setup
│   ├── models.py            # ORM models
│   └── repository.py        # DB read/write operations
│
├── config/
│   ├── __init__.py
│   └── settings.py          # Pydantic BaseSettings config
│
├── scripts/
│   └── seed_sample_docs.py  # Script to ingest sample PDFs for testing
│
├── tests/
│   ├── __init__.py
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   ├── test_qa.py
│   └── test_api.py
│
└── data/
    ├── uploads/             # Uploaded PDFs stored here
    ├── faiss_index/         # Persisted FAISS index files
    └── logs/                # SQLite database file


═══════════════════════════════════════════════
MODULE 1 — CONFIG (build this first)
═══════════════════════════════════════════════

File: config/settings.py

Use Pydantic BaseSettings to load all config from environment variables.
Include:

- OPENAI_API_KEY: str
- OLLAMA_BASE_URL: str = "http://localhost:11434"
- OLLAMA_MODEL: str = "llama3"
- EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
- CHUNK_SIZE_A: int = 256        # First benchmark chunk size
- CHUNK_SIZE_B: int = 512        # Second benchmark chunk size
- CHUNK_OVERLAP: int = 50
- TOP_K_RETRIEVAL: int = 5
- FAISS_INDEX_PATH: str = "data/faiss_index"
- UPLOAD_DIR: str = "data/uploads"
- DATABASE_URL: str = "sqlite+aiosqlite:///data/logs/docflow.db"
- API_KEY: str                   # For API authentication
- MAX_FILE_SIZE_MB: int = 50
- LOG_LEVEL: str = "INFO"

Create .env.example with all keys and placeholder values.


═══════════════════════════════════════════════
MODULE 2 — DATABASE (build second)
═══════════════════════════════════════════════

File: storage/models.py

Create these SQLAlchemy ORM models:

1. Document
   - id: UUID primary key
   - filename: str
   - file_path: str
   - chunk_size: int (which chunk size was used)
   - num_chunks: int
   - embedding_model: str
   - uploaded_at: datetime
   - status: str (pending, indexed, failed)

2. QueryLog
   - id: UUID primary key
   - document_id: UUID foreign key (nullable — can query across all docs)
   - question: str
   - answer: str
   - retrieved_chunks: JSON (list of chunk texts and scores)
   - llm_model: str
   - latency_ms: float
   - input_tokens: int
   - output_tokens: int
   - chunk_size_used: int
   - created_at: datetime

3. BenchmarkRun
   - id: UUID primary key
   - document_id: UUID foreign key
   - chunk_size: int
   - context_precision: float
   - answer_relevancy: float
   - faithfulness: float
   - num_questions: int
   - created_at: datetime

File: storage/database.py
- Async SQLAlchemy engine with aiosqlite
- create_all_tables() async function
- get_db() async session dependency for FastAPI

File: storage/repository.py
- Async CRUD functions for all three models
- log_query() — insert QueryLog row
- save_document() — insert Document row
- update_document_status() — update status field
- save_benchmark() — insert BenchmarkRun row
- get_query_history() — paginated query log retrieval
- get_benchmark_results() — retrieve all benchmarks for a document


═══════════════════════════════════════════════
MODULE 3 — INGESTION PIPELINE
═══════════════════════════════════════════════

File: ingestion/pdf_loader.py

- Use PyMuPDF (fitz) for PDF text extraction — it works natively 
  on Apple Silicon
- extract_text_from_pdf(file_path: str) -> str
- Handle multi-page PDFs
- Clean extracted text: remove excessive whitespace, fix line breaks
- Raise a clear custom exception if the PDF is encrypted or unreadable

File: ingestion/chunker.py

Implement TWO chunking strategies. Both must be available simultaneously:

Strategy A — Fixed Token Chunking:
- chunk_by_tokens(text: str, chunk_size: int, overlap: int) -> list[str]
- Use tiktoken (cl100k_base encoding) to count tokens accurately
- Respect sentence boundaries where possible — do not cut mid-sentence

Strategy B — Recursive Character Chunking:
- chunk_recursive(text: str, chunk_size: int, overlap: int) -> list[str]
- Use LangChain RecursiveCharacterTextSplitter as the implementation
- Separators: ["\n\n", "\n", ". ", " ", ""]

Default strategy is Strategy B for production, Strategy A for benchmarking.

File: ingestion/embedder.py

- Use sentence-transformers with model all-MiniLM-L6-v2
- Load model once at startup — do not reload per request
- embed_chunks(chunks: list[str]) -> np.ndarray
- Returns numpy array of shape (num_chunks, embedding_dim)
- Log embedding time per batch
- Handle batching internally for large documents (batch_size=64)


═══════════════════════════════════════════════
MODULE 4 — VECTOR STORE
═══════════════════════════════════════════════

File: retrieval/vector_store.py

- Use faiss-cpu (FAISS flat L2 index — IndexFlatL2)
- FAISSStore class with these methods:
  - build_index(embeddings: np.ndarray, chunks: list[str], 
                metadata: list[dict]) -> None
  - add_to_index(embeddings, chunks, metadata) -> None
  - search(query_embedding: np.ndarray, top_k: int) 
           -> list[dict] (chunk text + score + metadata)
  - save_index(path: str) -> None
  - load_index(path: str) -> None
  - Index persistence: save after every new document ingested
  - Store chunk text and metadata in a parallel list (not inside FAISS)
  - Metadata per chunk: document_id, filename, chunk_index, chunk_size

File: retrieval/retriever.py

- retrieve(question: str, top_k: int = 5) -> list[dict]
- Embed the question using the same embedder
- Call FAISSStore.search()
- Return ranked chunks with scores
- Log retrieval latency


═══════════════════════════════════════════════
MODULE 5 — QA CHAIN
═══════════════════════════════════════════════

File: qa/llm_client.py

Implement LLM client with automatic fallback:

Primary: OpenAI GPT-4o
- Use openai Python SDK
- If OPENAI_API_KEY is missing or API call fails — fall back to Ollama
- Return: answer text, input_tokens, output_tokens, model_used

Fallback: Ollama Llama 3
- Use ollama Python SDK or direct HTTP to localhost:11434
- If Ollama is also unavailable — raise a clean HTTPException 503

File: qa/prompt_templates.py

Define two prompt templates as Python strings:

1. QA_PROMPT — for answering questions:
"You are a precise document analysis assistant. 
Answer the question using ONLY the provided context.
If the answer is not in the context, say 
'I could not find this information in the provided documents.'
Do not hallucinate. Cite which part of the context 
supports your answer.

Context:
{context}

Question: {question}

Answer:"

2. SUMMARY_PROMPT — for document summarisation:
"Summarise the following document excerpt in 3-5 sentences. 
Focus on key facts, entities, and conclusions.

Document:
{context}

Summary:"

File: qa/chain.py

- Build LangChain RetrievalQA chain
- Use the custom retriever from retrieval/retriever.py
- Use the LLM client from qa/llm_client.py
- answer_question(question: str, document_id: str = None) -> dict
  Returns: answer, source_chunks, latency_ms, tokens_used, model_used
- Log every call to QueryLog via repository


═══════════════════════════════════════════════
MODULE 6 — EVALUATION
═══════════════════════════════════════════════

File: evaluation/ragas_eval.py

- Use Ragas 0.1.x (latest stable)
- Metrics to compute: context_precision, answer_relevancy, faithfulness
- evaluate_rag(questions: list[str], answers: list[str], 
               contexts: list[list[str]], 
               ground_truths: list[str]) -> dict
- Returns dict with metric names and float scores
- Use Ragas Dataset format correctly

File: evaluation/benchmark_runner.py

This is the most important evaluation file. It must:

1. Accept a document_id and a list of test questions with ground truths
2. Run the full RAG pipeline TWICE:
   - Run A: chunk_size=256 tokens
   - Run B: chunk_size=512 tokens
3. For each run:
   - Re-chunk and re-embed the document
   - Retrieve top-5 chunks per question
   - Generate answers via LLM
   - Compute Ragas metrics
4. Return a side-by-side comparison:
   {
     "chunk_256": {
       "context_precision": float,
       "answer_relevancy": float,
       "faithfulness": float,
       "avg_latency_ms": float
     },
     "chunk_512": {
       "context_precision": float,
       "answer_relevancy": float,
       "faithfulness": float,
       "avg_latency_ms": float
     },
     "winner": "chunk_256" | "chunk_512",
     "reasoning": str
   }
5. Save both BenchmarkRun rows to database


═══════════════════════════════════════════════
MODULE 7 — FASTAPI ROUTES
═══════════════════════════════════════════════

File: api/middleware.py

Implement API key authentication:
- Read X-API-Key header on every request except /health
- Compare against settings.API_KEY
- Return 401 if missing or wrong
- Use FastAPI middleware or dependency injection — your choice

File: api/routes/health.py

GET /health
- Returns: {"status": "ok", "version": "1.0.0", 
            "embedding_model": str, "llm": str}
- No auth required
- Check if FAISS index is loaded and report

File: api/routes/ingest.py

POST /ingest
- Accepts multipart file upload (PDF only)
- Validates: file type must be PDF, size under MAX_FILE_SIZE_MB
- Saves file to data/uploads/
- Runs full ingestion pipeline:
  - Extract text
  - Chunk with default strategy (recursive, chunk_size from settings)
  - Embed all chunks
  - Add to FAISS index
  - Save Document to database with status=indexed
- Returns: document_id, filename, num_chunks, 
           embedding_model, latency_ms
- Run ingestion in FastAPI BackgroundTask so upload returns immediately
- Include a GET /ingest/{document_id}/status endpoint to poll status

GET /documents
- List all ingested documents with metadata
- Paginated: ?page=1&limit=20

DELETE /documents/{document_id}
- Remove document record and its chunks from FAISS index
- Delete the uploaded PDF file

File: api/routes/query.py

POST /query
Request body:
{
  "question": str,           # required
  "document_id": str,        # optional — filter to one document
  "top_k": int,              # optional, default 5
  "include_sources": bool    # optional, default true
}

Response:
{
  "question": str,
  "answer": str,
  "sources": [               # if include_sources=true
    {
      "text": str,
      "score": float,
      "document": str,
      "chunk_index": int
    }
  ],
  "model_used": str,
  "latency_ms": float,
  "tokens": {
    "input": int,
    "output": int
  }
}

GET /query/history
- Return paginated query logs
- Filter by: ?document_id=&start_date=&end_date=

File: api/routes/benchmark.py

POST /benchmark
Request body:
{
  "document_id": str,
  "questions": list[str],
  "ground_truths": list[str]
}

- Runs benchmark_runner.run_benchmark()
- Returns full comparison results
- Saves to BenchmarkRun table

GET /benchmark/{document_id}
- Returns all benchmark runs for a document


═══════════════════════════════════════════════
MODULE 8 — MAIN APP ENTRY POINT
═══════════════════════════════════════════════

File: main.py

- Create FastAPI app with title, description, version
- Include all routers with prefixes:
  - /api/v1/ingest
  - /api/v1/query
  - /api/v1/benchmark
  - /health
- On startup:
  - Create all database tables
  - Load FAISS index if it exists on disk
  - Load embedding model into memory
  - Log startup configuration
- On shutdown:
  - Save FAISS index to disk
- Add CORS middleware (allow all origins for development)
- Add request logging middleware (log method, path, status, latency)
- Run with: uvicorn main:app --reload --port 8000


═══════════════════════════════════════════════
MODULE 9 — DEPLOYMENT
═══════════════════════════════════════════════

File: Dockerfile

FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p data/uploads data/faiss_index data/logs
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

File: railway.toml

[build]
builder = "dockerfile"

[deploy]
startCommand = "uvicorn main:app --host 0.0.0.0 --port $PORT"
healthcheckPath = "/health"
healthcheckTimeout = 300
restartPolicyType = "on_failure"


═══════════════════════════════════════════════
REQUIREMENTS.TXT — PIN THESE EXACTLY
═══════════════════════════════════════════════

fastapi==0.111.0
uvicorn[standard]==0.29.0
python-multipart==0.0.9
pydantic-settings==2.2.1
sqlalchemy==2.0.30
aiosqlite==0.20.0
pymupdf==1.24.3
tiktoken==0.7.0
langchain==0.2.1
langchain-community==0.2.1
langchain-openai==0.1.8
openai==1.30.1
sentence-transformers==2.7.0
faiss-cpu==1.8.0
numpy==1.26.4
ragas==0.1.9
ollama==0.2.1
python-dotenv==1.0.1
httpx==0.27.0
pytest==8.2.0
pytest-asyncio==0.23.7


═══════════════════════════════════════════════
README.MD — GENERATE THIS FULLY
═══════════════════════════════════════════════

The README must include:

# DocFlow QA — Scalable Intelligent Document Q&A Pipeline

## What It Does
(paragraph explanation)

## Architecture
(ASCII diagram showing: PDF Upload → Text Extraction → 
Chunking → Embedding → FAISS Index → Query → 
Retrieval → LLM → Answer + Logging)

## Tech Stack
(table with component and technology)

## Benchmark Results
| Metric | Chunk 256 | Chunk 512 |
(placeholder rows — fill after running)

## How To Run Locally
(step by step — clone, .env setup, pip install, 
ollama pull llama3, uvicorn)

## API Reference
(every endpoint with request/response examples)

## Deployment on Railway
(step by step)

## Key Design Decisions
(3-4 bullet points on why FAISS, why local embeddings, 
why fallback LLM, why async SQLite)


═══════════════════════════════════════════════
IMPLEMENTATION ORDER — FOLLOW THIS EXACTLY
═══════════════════════════════════════════════

Build in this order. Do not skip ahead:

1. Project structure and .gitignore and .env.example
2. config/settings.py
3. storage/models.py + storage/database.py + storage/repository.py
4. ingestion/pdf_loader.py
5. ingestion/chunker.py
6. ingestion/embedder.py
7. retrieval/vector_store.py
8. retrieval/retriever.py
9. qa/prompt_templates.py
10. qa/llm_client.py
11. qa/chain.py
12. api/middleware.py
13. api/routes/health.py
14. api/routes/ingest.py
15. api/routes/query.py
16. api/routes/benchmark.py
17. evaluation/ragas_eval.py
18. evaluation/benchmark_runner.py
19. main.py
20. Dockerfile + railway.toml
21. requirements.txt
22. README.md
23. tests/ — write tests for modules 4, 5, 6, 7
24. scripts/seed_sample_docs.py

After each module, verify it imports correctly before 
moving to the next.


═══════════════════════════════════════════════
QUALITY REQUIREMENTS — NON-NEGOTIABLE
═══════════════════════════════════════════════

- Every function must have a docstring
- Every route must have FastAPI description and response_model
- All database operations must be async
- All file I/O must handle exceptions with clear error messages
- No hardcoded strings — everything from settings
- No print() statements — use Python logging module throughout
- Type hints on every function signature
- The app must start cleanly with uvicorn main:app --reload 
  on a MacBook Air M4 with no CUDA errors
- Running pytest must pass all tests with no failures
- The /health endpoint must return 200 within 2 seconds of startup

═══════════════════════════════════════════════
FINAL VERIFICATION CHECKLIST
═══════════════════════════════════════════════

Before telling me you are done, verify each of these works:

[ ] uvicorn main:app --reload starts without errors
[ ] POST /ingest accepts a PDF and returns document_id
[ ] GET /ingest/{document_id}/status returns indexed
[ ] POST /query returns a real answer with sources
[ ] POST /benchmark runs both chunk sizes and returns comparison
[ ] GET /query/history returns logged queries
[ ] All pytest tests pass
[ ] README is complete with architecture diagram

Only tell me you are done when all 8 checks pass.