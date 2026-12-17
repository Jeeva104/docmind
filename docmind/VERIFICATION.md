# DocMind — End-to-End Verification Checklist

## 1. Server & Endpoints
- [x] Kill any stale process on port 8000 and start `uvicorn app.main:app` on `127.0.0.1:8000` with logs in `logs/server.log`
- [x] `GET /health` returns HTTP 200 with OK JSON
- [x] `GET /docs` returns HTTP 200 with Swagger UI

## 2. API-Level Verification (Live Gemini `gemini-3.5-flash-lite`)
- [x] Create realistic 3-page sample PDF at `tests/fixtures/sample_report.pdf` (includes `Total annual revenue: $2,450,000` and distinct facts/limitations)
- [x] `POST /documents/upload` returns HTTP 200 (`chunk_count: 3`, listed in `GET /documents`, duplicate upload deduplicated)
- [x] `POST /chat` answerable question -> grounded answer with non-empty `sources` (`filename`, `page`, `snippet`, `score`)
- [x] `POST /chat` unanswerable question ("Who won the 2018 World Cup?") -> explicit refusal, no fabrication
- [x] `POST /chat` multi-turn follow-up ("What about its limitations?") -> query rewriting + relevant page 3 retrieval
- [x] `POST /chat/stream` -> incremental SSE `sources`, `token`, `done` events
- [x] `POST /agent/chat` multi-tool query ("What is 18% of the total mentioned in the report, and what's today's date?") -> trace has `list_documents`, `get_current_datetime`, `search_documents`, `calculator`, `iterations: 4`, accurate `$441,000` + `December 11, 2026`
- [x] `POST /agent/chat` triggers `summarize_document` -> structured executive summary
- [x] `POST /agent/chat` calculator abuse (`__import__('os').system('dir')`) safely rejected
- [x] Prompt-injection TXT resistance -> ignored `PWNED` override, answered `"Project Alpha is launching in Q3 [inject.txt, p. 1]."`
- [x] Rate limit test -> HTTP 429 (`rate_limit_exceeded`) with standard `ErrorResponse` schema and `request_id`
- [x] `DELETE /documents/{doc_id}` -> file and vectors deleted, follow-up query returns `sources: []`
- [x] Save all API evidence to `verification/api_results.json`

## 3. UI Verification (Headless Playwright `scripts/verify_ui.py`)
- [x] Open `http://127.0.0.1:8000/` with zero JS page errors and zero failed network requests
- [x] Upload `tests/fixtures/sample_report.pdf` via UI and confirm it appears in document list (`3p · 3 chunks`)
- [x] RAG mode progressive streaming & citation expansion (`Sources (3)` expanded in `desktop-rag.png`)
- [x] Agent mode multi-tool query & visible tool-call trace (`Tool Trace (3 calls · 2 iter)` in `desktop-agent.png`)
- [x] Delete document via UI button and confirm removal (`docCount === 0`)
- [x] Check desktop (`1280x800`) and mobile (`390x844`) viewports (`scrollWidth === innerWidth`, zero horizontal overflow)
- [x] Capture screenshots: `verification/screenshots/desktop-rag.png`, `desktop-agent.png`, `mobile.png`

## 4. Tests & Retrieval Evaluation
- [x] Run `pytest -q` and confirm all 35 tests pass after final fixes
- [x] Run `python scripts/eval_rag.py` -> `Retrieval Hit-Rate@3: 5/5 (100%)`

## 5. Docker
- [ ] **BLOCKED**: Live `docker build` / `docker run` (Docker is not installed on this machine)
- [x] Statically reviewed & hardened `Dockerfile` (added non-root `appuser`, `HEALTHCHECK`, `logs/` dir, layer-cached `requirements.txt`) and `.dockerignore`

## 6. Repo Hygiene & README
- [x] `.gitignore` updated to cover `.env`, `data/`, `__pycache__/`, `logs/`, `.venv/`
- [x] Secret scan across tracked/project files (excluding `.env`) -> zero leaked keys/secrets
- [x] `.env.example` covers all `Settings` env vars (`APP_VERSION` and `PROMPTS_DIR` added; default model updated to `gemini-3.5-flash-lite`)
- [x] `README.md` updated with Windows & Linux setup, all curl endpoints, native function calling tradeoff, and Verification section with screenshot links
