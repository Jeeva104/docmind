# DocMind — Implementation Checklist

## Phase 1: Project Scaffold, Config & Health
- [x] Create project directory structure (`app/`, `tests/`, `scripts/`, `data/`)
- [x] Configure `.gitignore`, `.env.example`, `requirements.txt`
- [x] Implement `app/core/config.py` (pydantic-settings, fail-fast `GEMINI_API_KEY` validation)
- [x] Implement `app/core/logging.py` (structured JSON logging + request ID context)
- [x] Implement `app/core/exceptions.py` & consistent error schema
- [x] Implement `app/core/rate_limit.py` (in-memory rate limiter for chat endpoints)
- [x] Implement `app/schemas/` (health, documents, chat, agent, errors)
- [x] Implement `app/api/routes/health.py` and `app/main.py` (lifespan, CORS, middleware, routers)
- [x] Verify server starts and `/health` + `/docs` work

## Phase 2: Ingestion Pipeline, Vector Store & Document Routes
- [x] Implement `app/services/embeddings.py` (`EmbeddingProvider` ABC + `SentenceTransformerEmbeddingProvider` for `BAAI/bge-small-en-v1.5`)
- [x] Implement `app/services/vectorstore.py` (`VectorStore` ABC + `ChromaVectorStore` persistent impl)
- [x] Implement `app/services/chunking.py` (recursive splitter: 800 chars, 150 overlap, preserves page/section metadata)
- [x] Implement `app/services/loaders.py` (PDF via `pypdf`, DOCX via `python-docx`, TXT/MD)
- [x] Implement `app/services/ingestion.py` (validate, hash-dedupe, store file, extract, chunk, batch embed, upsert)
- [x] Implement `app/api/routes/documents.py` (`POST /documents/upload`, `GET /documents`, `DELETE /documents/{doc_id}`)
- [x] Verify upload, listing, deduplication, and deletion with a sample PDF

## Phase 3: RAG Chat (Citations, Memory, Query Rewriting, Streaming)
- [x] Create versioned prompts in `app/prompts/` (`rag_system.v1.md`, `query_rewrite.v1.md`)
- [x] Implement `app/services/memory.py` (`SessionMemory` ABC + `InMemorySessionStore`)
- [x] Implement `app/services/llm.py` (`LLMProvider` ABC + `GeminiLLMProvider` via `google-genai` SDK)
- [x] Implement `app/services/rag.py` (query rewrite, embed, retrieve, score threshold, prompt-injection-safe context, generate/stream, cite)
- [x] Implement `POST /chat` and `POST /chat/stream` (SSE) in `app/api/routes/chat.py`
- [x] Verify grounded RAG responses, citations, follow-up memory, and streaming (verified via mocked-LLM integration tests; live Gemini API requires user `GEMINI_API_KEY`)

## Phase 4: Tool-Calling Agent & Tools
- [x] Create agent prompt `app/prompts/agent_system.v1.md` and summarizer prompts
- [x] Implement `app/services/tools/base.py` and `app/services/tools/registry.py` (timeout, Pydantic arg validation, safe error return)
- [x] Implement `app/services/tools/search_documents.py`
- [x] Implement `app/services/tools/summarize_document.py` (map-reduce over chunks)
- [x] Implement `app/services/tools/calculator.py` (safe AST evaluator, no `eval()`)
- [x] Implement `app/services/tools/datetime_tool.py`
- [x] Implement `app/services/tools/list_documents.py`
- [x] Implement `app/services/agent.py` (native Gemini function calling loop, max 5 iterations, full step trace)
- [x] Implement `POST /agent/chat` in `app/api/routes/chat.py`
- [x] Verify multi-tool agent execution and trace output (verified via mocked-LLM integration tests; live Gemini API requires user `GEMINI_API_KEY`)

## Phase 5: Frontend
- [x] Build `app/static/index.html` (vanilla HTML/JS/CSS, dark-mode friendly, responsive)
- [x] Document upload panel, document list, delete buttons
- [x] RAG vs Agent mode toggle, streaming chat rendering, collapsible citations, visible agent tool trace
- [x] Mount static files & root index route in `app/main.py`

## Phase 6: Tests, Evaluation Script & Dockerfile
- [x] Unit tests: `tests/test_chunking.py`, `tests/test_calculator.py`, `tests/test_tool_registry.py`, `tests/test_rag_prompt.py`
- [x] Integration tests (mocked LLM): `tests/test_integration.py` (upload -> query -> sources, agent tool loop, delete removes vectors)
- [x] Evaluation script: `scripts/eval_rag.py` (5 sample Q/A pairs over sample doc reporting retrieval hit-rate)
- [x] `Dockerfile` and `.dockerignore`
- [x] Run `pytest` and verify all tests pass

## Phase 7: Documentation & End-to-End Verification
- [x] Write `README.md` (overview, Mermaid architecture diagram, setup, curl examples, design tradeoffs, limitations, future improvements)
- [x] Verify live server (`/health`, `/docs`, UI upload/toggle/delete via headless Chromium Playwright), `pytest`, and `eval_rag.py`

## Phase 8: Permission-Aware Multi-Tenant RAG & Leakage Suite
- [x] JWT authentication (`HS256`, bcrypt, expiry, JTI revocation, `JWT_SECRET` in `.env`) + 2 seeded demo tenants (`acme`, `globex`) x 3 roles (`admin`, `manager`, `employee`)
- [x] Native ChromaDB pre-`top_k` `where` ACL filtering (`tenant_id` + `role_<role>`), deny-by-default on untagged legacy chunks, backup script (`scripts/migrate_chroma.py`)
- [x] Tenant/role isolation across document listing/deletion/dedupe, RAG/streaming, session memory, all agent tools (`ToolContext`), and tenant-admin-only audit log (`GET /audit/logs`)
- [x] Frontend login, logout, tenant/role badges, role-tag checkboxes, admin audit log modal, and 401/403 handling
- [x] Leakage test suite (`tests/test_leakage.py`: 9/9 passed)
- [x] Re-run `pytest -v` (45/45 passed), `eval_rag.py` (5/5 100%), `verify_ui.py` (PASS), and `verify_api.py` (18/18 PASS)
- [ ] Re-run Docker build & `scripts/verify_docker.py` on the multi-tenant image (BLOCKED: Docker Desktop daemon is stopped)
