# DocMind — Document Q&A Chatbot with RAG & Tool-Calling Agent

**DocMind** is a production-structured, portfolio-grade Document Q&A system built with **FastAPI**, **ChromaDB**, **Sentence-Transformers (`BAAI/bge-small-en-v1.5`)**, and **Google Gemini (`google-genai`)**. Users upload PDF, DOCX, TXT, or Markdown documents, query them with grounded inline citations (with SSE streaming and conversational memory), or delegate multi-step analytical workflows to a native tool-calling agent.

---

## Architecture

```mermaid
flowchart LR
    UI["Vanilla HTML/JS UI\n(static/index.html)"] --> API["FastAPI Layer\n(Request ID, Rate Limit, Error Schema)"]
    API --> DOCS["/documents/*\nIngestionService"]
    API --> CHAT["/chat & /chat/stream\nRAGService"]
    API --> AGENT["/agent/chat\nAgentService"]

    DOCS --> LOAD["Loaders\n(PDF, DOCX, TXT, MD)"]
    LOAD --> CHUNK["Recursive Chunker\n(800 chars / 150 overlap)"]
    CHUNK --> EMB["EmbeddingProvider\n(BGE-small-en-v1.5)"]
    EMB --> VS["VectorStore\n(ChromaDB on disk)"]
    DOCS --> REG["DocumentRegistry\n(data/documents.json)"]

    CHAT --> MEM["SessionMemory\n(In-memory turns)"]
    CHAT --> EMB
    CHAT --> VS
    CHAT --> LLM["LLMProvider\n(Gemini 2.5 Flash)"]

    AGENT --> MEM
    AGENT --> LLM
    AGENT --> TOOLS["ToolRegistry"]
    TOOLS --> T1["search_documents"]
    TOOLS --> T2["summarize_document"]
    TOOLS --> T3["calculator (AST)"]
    TOOLS --> T4["get_current_datetime"]
    TOOLS --> T5["list_documents"]
    T1 --> CHAT
    T2 --> VS
    T2 --> LLM
```

---

## Features

- **Document Ingestion (`POST /documents/upload`, `GET /documents`, `DELETE /documents/{doc_id}`)**:
  - Multi-file upload supporting `.pdf`, `.docx`, `.txt`, `.md` up to `20 MB` (configurable).
  - SHA-256 content-hash deduplication prevents indexing duplicate files.
  - Preserves `doc_id`, `filename`, `page`, `chunk_index`, and detected `section` metadata.
  - Clean deletion removes the stored source file, registry metadata, and all Chroma vectors.
- **Conversational RAG (`POST /chat`, `POST /chat/stream`)**:
  - Multi-turn session memory with standalone query rewriting for follow-up questions.
  - Cosine similarity search filterable by `doc_ids`, gated by `RAG_SCORE_THRESHOLD`.
  - Prompt-injection hygiene: retrieved chunks are wrapped in `<retrieved_context>` delimiters and treated strictly as untrusted data.
  - Grounded answers with inline citations and structured `sources` payload, plus Server-Sent Events (SSE) token streaming.
- **Native Tool-Calling Agent (`POST /agent/chat`)**:
  - Multi-step function-calling loop (up to `AGENT_MAX_ITERATIONS`, default `5`) returning a full execution trace (`tool`, `args`, `result_preview`, `latency_ms`, `success`).
  - Registry-driven tools with Pydantic argument validation, per-call timeouts, and safe error dicts returned to the LLM.
  - Includes a **safe AST-based `calculator`** (no `eval()`), `search_documents`, map-reduce `summarize_document`, `get_current_datetime` (IANA timezones), and `list_documents`.
- **Single-Page UI (`GET /`)**:
  - Dark-mode responsive interface with drag-and-drop upload, document filtering, RAG vs Agent mode toggle, live SSE token streaming, collapsible source citations, and visible agent tool traces.

---

## Setup & Running Locally

### Prerequisites
- Python 3.11+
- A Google Gemini API key (`GEMINI_API_KEY`)

### Windows (PowerShell)
```powershell
cd docmind
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY=your_actual_key

python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Linux / macOS
```bash
cd docmind
python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_actual_key

uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- Web UI: `http://127.0.0.1:8000`
- Swagger / OpenAPI docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

*(Note: On first startup, `BAAI/bge-small-en-v1.5` (~133 MB) is downloaded once and cached locally by HuggingFace.)*

### Run with Docker

**Linux / macOS:**
```bash
docker build -t docmind .
docker run --rm -p 8001:8000 --env-file .env -v "$(pwd)/data:/app/data" docmind
```

**Windows (PowerShell):**
```powershell
docker build -t docmind .
docker run --rm -p 8001:8000 --env-file .env -v "${PWD}\data:/app/data" docmind
```

---

## API Examples (`curl`)

### 1. Health Check
```bash
curl -s http://127.0.0.1:8000/health
```

### 2. Upload Document(s)
```bash
curl -s -X POST http://127.0.0.1:8000/documents/upload \
  -F "files=@tests/fixtures/sample_report.pdf"
```

### 3. List Documents
```bash
curl -s http://127.0.0.1:8000/documents
```

### 4. RAG Chat (JSON)
```bash
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What was the total annual revenue?",
    "top_k": 5
  }'
```

### 5. RAG Chat (SSE Streaming)
```bash
curl -N -X POST http://127.0.0.1:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the known system limitations?"}'
```

### 6. Tool-Calling Agent
```bash
curl -s -X POST http://127.0.0.1:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What is 18% of the total mentioned in the report, and what is today'\''s date?"
  }'
```

### 7. Delete Document
```bash
curl -s -X DELETE http://127.0.0.1:8000/documents/<doc_id>
```

---

## Testing & Retrieval Evaluation

```bash
# Run unit + integration tests (LLM mocked, deterministic embeddings + real ChromaDB)
python -m pytest -q

# Run retrieval hit-rate evaluation over 5 Q/A pairs (uses real BGE-small + ChromaDB)
python scripts/eval_rag.py
```

---

## Design Decisions & Tradeoffs

| Decision | Choice | Rationale & Tradeoff |
|---|---|---|
| **Chunk Size & Overlap** | `800` chars / `150` overlap | Balances semantic precision (~150–200 tokens, fitting well within `bge-small`'s 512-token window) against preserving surrounding context across sentence boundaries. Larger chunks dilute cosine similarity; smaller chunks fragment multi-sentence facts. |
| **Embedding Model** | `BAAI/bge-small-en-v1.5` | 384-dimensional local model with strong MTEB retrieval scores and fast CPU inference via threadpool offloading (`asyncio.to_thread`), avoiding external embedding API costs/latency. |
| **Vector Store** | Persistent `ChromaDB` | Zero-infrastructure embedded persistence with native metadata filtering (`doc_id`) and cosine space support. Abstracted behind `VectorStore` ABC so migrating to Qdrant, pgvector, or FAISS requires changing only one module. |
| **Native Function Calling** | Gemini `FunctionDeclaration` (`AFC` disabled) | Uses Gemini's native structured tool-calling protocol rather than brittle regex/ReAct text parsing, preserves raw `Content` (including thinking signatures across turns), and delegates execution to a Pydantic-validated `ToolRegistry`. |
| **Prompt Management** | Versioned `.md` files (`app/prompts/*.v1.md`) | Separates prompt engineering from Python control flow and makes prompt iterations auditable in version control. |
| **Calculator Safety** | Strict AST evaluator | Evaluates arithmetic via Python `ast.parse` with an explicit node/function whitelist and exponent caps—eliminating code injection risks associated with `eval()`. |

---

## Verification

End-to-end verification checks were executed against the completed codebase (full results recorded in [VERIFICATION.md](VERIFICATION.md) and [verification/api_results.json](verification/api_results.json)):

- **Automated Test Suite (`pytest -q`)**: **35 passed** covering chunking, AST calculator safety, tool registry validation/timeouts, config validation, prompt-injection delimiters, mocked-LLM RAG/Agent flows, rate limiting, and real persistent ChromaDB indexing/deletion.
- **Retrieval Evaluation (`scripts/eval_rag.py`)**: **5/5 (100%) Hit-Rate@3** over a 3-page report using real `BAAI/bge-small-en-v1.5` and `ChromaVectorStore`.
- **Live Server & API Endpoints (Live Gemini `gemini-3.5-flash-lite`)**: Verified `GET /health` (200), `GET /docs` (200 Swagger UI), `POST /documents/upload` (200, chunked & indexed `tests/fixtures/sample_report.pdf`), `GET /documents`, duplicate upload deduplication, grounded `POST /chat` with citations, out-of-scope refusal, follow-up query rewriting, `POST /chat/stream` SSE, `POST /agent/chat` multi-tool trace (`search_documents`, `calculator`, `get_current_datetime`, `summarize_document`), calculator abuse rejection, prompt-injection TXT resistance, `DELETE /documents/{doc_id}` vector removal, and HTTP `429` rate limiting.
- **Headless Playwright UI (`scripts/verify_ui.py`)**: Verified desktop (`1280x800`) and mobile (`390x844`) layouts with zero JS page errors, zero failed network requests, zero horizontal overflow, PDF upload, live RAG streaming with expanded citations, live Agent multi-tool trace, and document deletion.
- **Docker**: Live `docker build` / `docker run` check was **BLOCKED** because Docker is not installed on this host (`Dockerfile` was statically reviewed and hardened with a non-root `appuser` and `HEALTHCHECK`).

### Screenshots
- Desktop RAG Mode (`1280x800`): [desktop-rag.png](verification/screenshots/desktop-rag.png)
- Desktop Agent Mode (`1280x800`): [desktop-agent.png](verification/screenshots/desktop-agent.png)
- Mobile Viewport (`390x844`): [mobile.png](verification/screenshots/mobile.png)

---

## Limitations

- **Scanned PDFs**: `pypdf` extracts embedded text layers; image-only scanned PDFs require an upstream OCR step (e.g., Tesseract or Vision OCR).
- **Single-Node State**: `InMemorySessionStore`, `InMemoryRateLimiter`, and `data/documents.json` are local to a single worker process and do not share state across horizontally scaled replicas.
- **Dense-Only Retrieval**: Exact SKU codes, acronyms, or rare identifiers can underperform pure semantic similarity without lexical matching.

---

## Future Improvements

- **Hybrid Search**: Combine dense embeddings with BM25 / sparse retrieval (Reciprocal Rank Fusion) for exact keyword + semantic recall.
- **Cross-Encoder Reranker**: Add a `bge-reranker-base` stage after initial top-20 recall to boost top-5 precision.
- **Authentication & Multi-Tenancy**: Add JWT / API-key auth and per-tenant collection/metadata isolation.
- **Distributed State**: Move session memory and rate limiting to Redis and document metadata to PostgreSQL.
- **Automated Evaluation**: Integrate RAGAS / faithfulness & context-precision metrics into CI.
