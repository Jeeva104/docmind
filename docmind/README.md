# DocMind — Multi-Tenant Document Q&A Chatbot with RAG & Tool-Calling Agent

**DocMind** is a production-structured, permission-aware multi-tenant Document Q&A system built with **FastAPI**, **ChromaDB**, **Sentence-Transformers (`BAAI/bge-small-en-v1.5`)**, **PyJWT + bcrypt**, and **Google Gemini (`google-genai`)**. Users sign in with a tenant- and role-scoped JWT, upload PDF/DOCX/TXT/MD documents, query them with grounded inline citations (with SSE streaming and isolated conversational memory), or delegate multi-step analytical workflows to a native tool-calling agent.

---

## Architecture

```mermaid
flowchart LR
    UI["Vanilla HTML/JS UI\n(Login, Tenant/Role, Audit Log)"] --> AUTH["JWT Middleware\n(HS256 + bcrypt + JTI Revocation)"]
    AUTH --> API["FastAPI Layer\n(Request ID, Rate Limit, Error Schema)"]
    API --> AUTHR["/auth/*\nAuthService"]
    API --> DOCS["/documents/*\nIngestionService (RBAC)"]
    API --> CHAT["/chat & /chat/stream\nRAGService"]
    API --> AGENT["/agent/chat\nAgentService"]
    API --> AUDIT["/audit/logs\nAuditService (Tenant Admin Only)"]

    DOCS --> LOAD["Loaders\n(PDF, DOCX, TXT, MD)"]
    LOAD --> CHUNK["Recursive Chunker\n(800 chars / 150 overlap)"]
    CHUNK --> EMB["EmbeddingProvider\n(BGE-small-en-v1.5)"]
    EMB --> VS["VectorStore\n(ChromaDB Native ACL where-filter)"]
    DOCS --> REG["DocumentRegistry\n(data/documents.json)"]

    CHAT --> MEM["SessionMemory\n(tenant + user + session)"]
    CHAT --> EMB
    CHAT --> VS
    CHAT --> LLM["LLMProvider\n(Gemini 3.5 Flash-Lite)"]

    AGENT --> MEM
    AGENT --> LLM
    AGENT --> TOOLS["ToolRegistry (ToolContext from JWT)"]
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

## Permission Model & Multi-Tenant Isolation

- **Authentication**: `POST /auth/login` verifies bcrypt-hashed passwords and issues an HS256 JWT containing `sub`, `tenant_id`, `role`, `jti`, `iat`, and `exp`. Signing secret is loaded from `JWT_SECRET` in `.env` (fails fast if missing or `< 16` chars). `POST /auth/logout` revokes the token's `jti`.
- **Roles & RBAC**:
  - `admin`: Upload, delete, query, run agent tools, and read tenant-scoped audit logs (`GET /audit/logs`).
  - `manager`: Upload, delete (documents accessible to `manager`), query, and run agent tools within their tenant. Cannot read audit logs.
  - `employee`: Read-only access to documents tagged for `employee` within their tenant. Cannot upload, delete, or read audit logs.
- **Native Vector ACL Filtering**: Every chunk uploaded through `IngestionService` is tagged with `tenant_id`, `role_admin`, `role_manager`, `role_employee`, `allowed_roles`, `uploaded_by`, and `doc_id`. Retrieval applies `$and: [tenant_id == token.tenant_id, role_<token.role> == true]` **inside the ChromaDB `where` query before `top_k`**. No post-filtering is performed, and tenant/role claims are **never** accepted from request bodies, query params, prompts, or LLM tool arguments (`extra="forbid"`).
- **Deny-by-Default**: Untagged legacy chunks (missing `tenant_id` or role flags) are inaccessible to all tenants and roles. Run `python scripts/migrate_chroma.py` to back up existing data and verify untagged chunk isolation.
- **Scoped Dedupe, Memory, Tools & Audit**:
  - Hash deduplication (`find_by_hash`) is scoped strictly to `tenant_id`.
  - Conversation memory keys are `(tenant_id, username, session_id)` so guessing a `session_id` cannot leak another user's history.
  - Agent tools receive a server-built `ToolContext` derived solely from the verified JWT.
  - `AuditService` records `username`, `tenant_id`, `role`, `timestamp`, `query`, `retrieved_doc_ids`, `retrieved_chunk_ids`, and `tool_calls` to `data/audit_log.jsonl`. Only a tenant `admin` can read logs for their own `tenant_id`.

### Seeded Demo Accounts

| Tenant | Username | Password | Role |
|---|---|---|---|
| `acme` | `acme-admin` | `AcmeAdmin!2026` | `admin` |
| `acme` | `acme-manager` | `AcmeManager!2026` | `manager` |
| `acme` | `acme-employee` | `AcmeEmployee!2026` | `employee` |
| `globex` | `globex-admin` | `GlobexAdmin!2026` | `admin` |
| `globex` | `globex-manager` | `GlobexManager!2026` | `manager` |
| `globex` | `globex-employee` | `GlobexEmployee!2026` | `employee` |

---

## Setup & Running Locally

### Prerequisites
- Python 3.11+
- A Google Gemini API key (`GEMINI_API_KEY`)
- A strong `JWT_SECRET` (at least 16 characters; generate with `python -c "import secrets; print(secrets.token_urlsafe(48))"`)

### Windows (PowerShell)
```powershell
cd docmind
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY and JWT_SECRET

python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Linux / macOS
```bash
cd docmind
python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GEMINI_API_KEY and JWT_SECRET

uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- Web UI: `http://127.0.0.1:8000`
- Swagger / OpenAPI docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### Run with Docker

**Windows (PowerShell):**
```powershell
cd docmind
docker build -t docmind .
docker run --rm -p 8001:8000 --env-file .env -v "${PWD}\data:/app/data" docmind
```

**Linux / macOS:**
```bash
cd docmind
docker build -t docmind .
docker run --rm -p 8001:8000 --env-file .env -v "$(pwd)/data:/app/data" docmind
```

---

## API Examples (`curl`)

### 1. Health Check
```bash
curl -s http://127.0.0.1:8000/health
```

### 2. Login & Get JWT
```bash
TOKEN=$(curl -s -X POST http://127.0.0.1:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"acme-admin","password":"AcmeAdmin!2026"}' | python -c "import sys,json; print(json.load(sys.stdin)['access_token'])")
```

### 3. Current User & Logout
```bash
curl -s http://127.0.0.1:8000/auth/me -H "Authorization: Bearer $TOKEN"
curl -s -X POST http://127.0.0.1:8000/auth/logout -H "Authorization: Bearer $TOKEN"
```

### 4. Upload Document(s) (`admin`/`manager` only)
```bash
curl -s -X POST http://127.0.0.1:8000/documents/upload \
  -H "Authorization: Bearer $TOKEN" \
  -F "files=@tests/fixtures/sample_report.pdf" \
  -F "allowed_roles=admin,manager,employee"
```

### 5. List Accessible Documents
```bash
curl -s http://127.0.0.1:8000/documents \
  -H "Authorization: Bearer $TOKEN"
```

### 6. RAG Chat (JSON & SSE Streaming)
```bash
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question":"What was the total annual revenue?","top_k":5}'

curl -N -X POST http://127.0.0.1:8000/chat/stream \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the known system limitations?"}'
```

### 7. Tool-Calling Agent
```bash
curl -s -X POST http://127.0.0.1:8000/agent/chat \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"message":"What is 18% of the total mentioned in the report, and what is today'\''s date?"}'
```

### 8. Audit Log (`admin` only, tenant-scoped)
```bash
curl -s "http://127.0.0.1:8000/audit/logs?limit=20" \
  -H "Authorization: Bearer $TOKEN"
```

### 9. Delete Document (`admin`/`manager` within tenant)
```bash
curl -s -X DELETE http://127.0.0.1:8000/documents/<doc_id> \
  -H "Authorization: Bearer $TOKEN"
```

---

## Testing, Leakage Suite & Evaluation

```bash
# Run full unit, integration, and multi-tenant leakage test suite (45 tests)
python -m pytest -v

# Run retrieval hit-rate evaluation over 5 Q/A pairs (uses real BGE-small + ChromaDB)
python scripts/eval_rag.py

# Back up Chroma data and verify untagged legacy chunks are denied by default
python scripts/migrate_chroma.py
```

---

## Tech Stack — What Is Used, Why & How

| Component | Technology | Why It Is Used | How It Is Used |
|---|---|---|---|
| **API Framework** | `FastAPI` + `Uvicorn` | Async support, automatic OpenAPI docs (`/docs`), Pydantic integration, clean DI | App factory in `app/main.py` mounts routers (`/health`, `/auth`, `/documents`, `/chat`, `/agent/chat`, `/audit`), CORS, request-ID middleware, and error handlers |
| **Config & Validation** | `Pydantic v2` + `pydantic-settings` | Type-safe runtime validation and fail-fast env loading | `Settings` in `app/core/config.py` loads `.env` and rejects missing/weak `GEMINI_API_KEY` or `JWT_SECRET` at startup |
| **Authentication** | `PyJWT` (HS256) + `bcrypt` | Stateless signed tokens with tenant/role claims; salted password hashing | `AuthService` verifies passwords, issues expiring JWTs with `sub`, `tenant_id`, `role`, `jti`, and revokes `jti` on `/auth/logout` |
| **Document Loaders** | `pypdf`, `python-docx`, UTF-8 text/MD | Reliable local extraction across common office formats | `app/services/loaders.py` extracts page-numbered text (PDF), headings/tables (DOCX), and markdown/text |
| **Chunking** | Custom recursive splitter | Keeps semantic boundaries intact and preserves provenance | `app/services/chunking.py` splits into `800`-char chunks with `150`-char overlap, preserving `page`, `chunk_index`, and `section` |
| **Embeddings** | `sentence-transformers` (`BAAI/bge-small-en-v1.5`) | Free, local, 384-dim embeddings with strong retrieval accuracy | `SentenceTransformerEmbeddingProvider` embeds chunks in batches inside `asyncio.to_thread` and prefixes queries for asymmetric search |
| **Vector Store** | `ChromaDB` (persistent on disk) | Embedded persistence with native cosine search + metadata ACL filtering | `ChromaVectorStore` stores vectors in `data/chroma` and enforces `$and: [tenant_id, role_<role>]` inside `where` before `top_k` |
| **LLM & Agent** | Google Gemini via `google-genai` (`gemini-3.5-flash-lite`) | Fast, low-cost generation with native structured function calling | `GeminiLLMProvider` powers grounded RAG, SSE token streaming, query rewriting, map-reduce summarization, and the multi-step tool loop (`AFC` disabled) |
| **Tool Safety** | `ToolRegistry` + Python `ast` | Safe, extensible tool execution with timeouts and no `eval()` | `AgentService` passes a JWT-derived `ToolContext` to each tool; `calculator.py` parses arithmetic via an explicit AST whitelist |
| **Audit Logging** | Append-only JSONL (`AuditService`) | Tamper-resistant compliance trail scoped per tenant | Records `username`, `tenant_id`, `role`, `timestamp`, `query`, `retrieved_doc_ids`, `retrieved_chunk_ids`, and `tool_calls` in `data/audit_log.jsonl`; readable only by tenant `admin` |
| **Frontend** | Vanilla HTML/CSS/JS | Zero build step, served directly by FastAPI | `app/static/index.html` provides login/logout, tenant/role badges, role-tagged upload, RAG/Agent toggle, SSE streaming, citations, tool trace, and audit log viewer |
| **Testing & Eval** | `pytest`, `httpx`, `Playwright` | Automated unit, integration, security-leakage, and real-browser verification | `tests/` (45 tests incl. 9 leakage tests), `scripts/eval_rag.py`, `scripts/verify_api.py`, `scripts/verify_ui.py`, `scripts/verify_docker.py` |
| **Packaging** | `Docker` (`python:3.11-slim`, CPU PyTorch) | Reproducible, isolated deployment | Non-root `appuser`, layer-cached `requirements.txt`, `HEALTHCHECK`, and persistent `/app/data` volume |

---

## Design Decisions & Tradeoffs

| Decision | Choice | Rationale & Tradeoff |
|---|---|---|
| **Chunk Size & Overlap** | `800` chars / `150` overlap | Balances semantic precision (~150–200 tokens, inside `bge-small`'s 512-token window) against preserving surrounding context across sentence boundaries. |
| **Embedding Model** | `BAAI/bge-small-en-v1.5` | 384-dimensional local model with strong MTEB retrieval scores and fast CPU inference via `asyncio.to_thread`, avoiding external embedding API costs. |
| **Vector Store** | Persistent `ChromaDB` | Zero-infrastructure embedded persistence with native `$and` metadata filtering (`tenant_id` + `role_<role>`). Abstracted behind `VectorStore` ABC for swapping to Qdrant/pgvector/FAISS. |
| **Permission Enforcement** | Pre-`top_k` native `where` filter | Enforcing tenant/role ACL inside ChromaDB prevents both cross-tenant leakage and top-k starvation (unlike post-filtering). |
| **Native Function Calling** | Gemini `FunctionDeclaration` (`AFC` disabled) | Uses native structured tool calling while preserving raw `Content` (including thinking signatures) and enforcing `ToolContext` derived strictly from the JWT. |
| **Prompt Management** | Versioned `.md` files (`app/prompts/*.v1.md`) | Separates prompt engineering from Python control flow and makes prompt iterations auditable. |
| **Calculator Safety** | Strict AST evaluator | Whitelist-only `ast.parse` evaluator with exponent caps — no `eval()`. |

---

## Verification

Full checklist is recorded in [VERIFICATION.md](VERIFICATION.md) with machine-readable artifacts in [verification/api_results.json](verification/api_results.json), [verification/ui_results.json](verification/ui_results.json), and [verification/docker_results.json](verification/docker_results.json).

| Check | Command | Result |
|---|---|---|
| **Unit, Integration & Leakage Tests** | `python -m pytest -v` | **45 passed**, 1 upstream Chroma warning (`9/9` leakage tests in `tests/test_leakage.py`) |
| **Retrieval Hit-Rate@3** | `python -u scripts/eval_rag.py` | **5/5 (100%)** (`0.709`, `0.649`, `0.625`, `0.734`, `0.828`) |
| **Legacy Backup & Deny-by-Default** | `python scripts/migrate_chroma.py` | Backed up `data/`; **5/5** untagged legacy chunks confirmed inaccessible |
| **Live Gemini API + Auth/RBAC** | `python scripts/verify_api.py` | **18/18 PASS** (`/health`, `/docs`, `401`/`403`, upload/dedupe, RAG, refusal, follow-up rewrite, SSE, multi-tool agent, summarizer, calculator abuse refusal, prompt-injection resistance, tenant-isolated audit log, delete, `429` rate limit) |
| **Playwright UI (Desktop & Mobile)** | `python scripts/verify_ui.py` | **PASS** (login, tenant/role badges, streaming + expanded citations, 3-tool agent trace, 10-row audit modal, delete, logout, tampered-token `401` handling, 0 overflow on `1280x800` & `390x844`) |
| **Secret Scan** | PowerShell `Select-String` | **0 matches** in `app/`, `scripts/`, `tests/`, `verification/` |
| **Docker (Multi-Tenant Rebuild)** | `docker build` + `verify_docker.py` | **Pending/Blocked** — Docker Desktop daemon was stopped during the latest run (prior pre-auth Docker build/run & volume persistence passed) |

### Screenshots
- Desktop RAG Mode (`1280x800`): [desktop-rag.png](verification/screenshots/desktop-rag.png)
- Desktop Agent Mode (`1280x800`): [desktop-agent.png](verification/screenshots/desktop-agent.png)
- Mobile Viewport (`390x844`): [mobile.png](verification/screenshots/mobile.png)

---

## Known Limitations

- **Demo User Store & Revocation List**: Users are seeded in memory with bcrypt hashes, and revoked JWT `jti` entries reset on server restart (use PostgreSQL + Redis in production).
- **Single-Node State**: `InMemorySessionStore`, `InMemoryRateLimiter`, `data/documents.json`, and `data/audit_log.jsonl` are local to a single worker process.
- **Scanned PDFs**: `pypdf` extracts embedded text layers; image-only scanned PDFs require external OCR preprocessing.
- **Dense-Only Retrieval**: Exact SKU codes, legacy identifiers, or rare acronyms would benefit from hybrid BM25 + dense search and a cross-encoder reranker.
- **Default Wildcard CORS**: `CORS_ORIGINS` defaults to `["*"]` for local dev; restrict to explicit origins in production.
